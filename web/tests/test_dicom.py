"""Check site/js/dicom.js against pydicom across transfer syntaxes and pixel formats.
Usage: python -I tests/test_dicom.py SAMPLE.dcm   (run from the project root; needs pydicom, pylibjpeg[all], pyjpegls, python-gdcm)
Variants are derived from the sample in a temp directory; nothing derived from it is kept."""
import copy, json, os, subprocess, sys, tempfile
import numpy as np, pydicom, gdcm
from pydicom.uid import (ImplicitVRLittleEndian, ExplicitVRLittleEndian, ExplicitVRBigEndian, RLELossless,
                         JPEG2000Lossless, JPEGLSLossless, JPEGLosslessSV1, JPEGBaseline8Bit)
from pydicom.pixels import apply_modality_lut, apply_voi_lut, apply_windowing

def reference(path):
    """8-bit renderings for each VOI option, in the order dicom.js lists them."""
    ds = pydicom.dcmread(path); x = apply_modality_lut(ds.pixel_array, ds).astype(np.float64); outs = []
    shape = str(ds.get('PresentationLUTShape', '')).upper()
    inv = shape == 'INVERSE' if shape else ds.PhotometricInterpretation == 'MONOCHROME1'
    q = lambda y: np.floor(np.clip(1 - y if inv else y, 0, 1) * 255 + 0.5).astype(np.uint8)   # round half up, as Math.round
    for k, item in enumerate(ds.get('VOILUTSequence', [])):
        bits = item.LUTDescriptor[2]
        outs.append(q(apply_voi_lut(np.rint(x).astype(ds.pixel_array.dtype), ds, index=k, prefer_lut=True) / (2 ** bits - 1)))
    wc = ds.get('WindowCenter'); n = 0 if wc is None else (len(wc) if isinstance(wc, pydicom.multival.MultiValue) else 1)
    for k in range(n):
        y = apply_windowing(x, ds, index=k)
        lo, hi = (0, 2 ** ds.BitsStored - 1) if ds.PixelRepresentation == 0 else (-2 ** (ds.BitsStored - 1), 2 ** (ds.BitsStored - 1) - 1)
        if 'RescaleSlope' in ds: lo, hi = lo * float(ds.RescaleSlope) + float(ds.RescaleIntercept), hi * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        outs.append(q((y - lo) / (hi - lo)))
    outs.append(q((x - x.min()) / max(x.max() - x.min(), 1)))
    return outs

def gdcm_transcode(src, dst, ts):
    r = gdcm.ImageReader(); r.SetFileName(src); assert r.Read()
    c = gdcm.ImageChangeTransferSyntax(); c.SetTransferSyntax(gdcm.TransferSyntax(ts)); c.SetInput(r.GetImage()); assert c.Change()
    w = gdcm.ImageWriter(); w.SetFileName(dst); w.SetFile(r.GetFile()); w.SetImage(c.GetOutput()); assert w.Write()

base = pydicom.dcmread(sys.argv[1]); fails = 0
with tempfile.TemporaryDirectory() as d:
    def save(name, ds, **kw):
        p = os.path.join(d, name + '.dcm'); ds.save_as(p, **kw); return p
    def edit(fn):
        ds = copy.deepcopy(base); fn(ds); return ds
    cases = {}
    cases['explicit LE (original)'] = save('orig', base)
    def imp(ds): ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
    cases['implicit LE'] = save('implicit', edit(imp))
    def be(ds): del ds.VOILUTSequence; ds.PixelData = ds.pixel_array.astype('>u2').tobytes(); ds.file_meta.TransferSyntaxUID = ExplicitVRBigEndian
    cases['explicit BE (retired)'] = os.path.join(d, 'be.dcm'); pydicom.dcmwrite(cases['explicit BE (retired)'], edit(be), implicit_vr=False, little_endian=False, force_encoding=True)
    for name, uid in [('RLE lossless', RLELossless), ('JPEG 2000 lossless', JPEG2000Lossless), ('JPEG-LS lossless', JPEGLSLossless)]:
        ds = copy.deepcopy(base); ds.compress(uid); cases[name] = save(name.split()[0], ds)
    cases['JPEG lossless SV1'] = os.path.join(d, 'jls1.dcm'); gdcm_transcode(cases['explicit LE (original)'], cases['JPEG lossless SV1'], gdcm.TransferSyntax.JPEGLosslessProcess14_1)
    def no_lut(ds): del ds.VOILUTSequence
    cases['windows only'] = save('win', edit(no_lut))
    def no_voi(ds): del ds.VOILUTSequence, ds.WindowCenter, ds.WindowWidth
    cases['no VOI info'] = save('novoi', edit(no_voi))
    def mono1(ds):
        no_lut(ds); a = ds.pixel_array; ds.PixelData = ((2 ** ds.BitsStored - 1) - a).astype(a.dtype).tobytes()
        ds.PhotometricInterpretation = 'MONOCHROME1'; ds.PresentationLUTShape = 'INVERSE'
        ds.WindowCenter = [(2 ** ds.BitsStored - 1) - float(c) for c in ds.WindowCenter]
    cases['MONOCHROME1 + INVERSE'] = save('mono1', edit(mono1))
    def mono1_noshape(ds): mono1(ds); del ds.PresentationLUTShape
    cases['MONOCHROME1, no LUT shape'] = save('mono1b', edit(mono1_noshape))
    def signed(ds):
        no_lut(ds); a = ds.pixel_array.astype(np.int32) - 8192; ds.PixelData = a.astype('<i2').tobytes(); ds.PixelRepresentation = 1
        ds.BitsStored = 16; ds.HighBit = 15; ds.RescaleIntercept = 8192; ds.RescaleSlope = 1
    cases['signed + rescale'] = save('signed', edit(signed))
    def sigmoid(ds): no_lut(ds); ds.VOILUTFunction = 'SIGMOID'
    cases['sigmoid window'] = save('sigmoid', edit(sigmoid))
    def exact(ds): no_lut(ds); ds.VOILUTFunction = 'LINEAR_EXACT'
    cases['linear-exact window'] = save('exact', edit(exact))
    def eight(ds):
        no_voi(ds); ds.PixelData = (ds.pixel_array >> 6).astype(np.uint8).tobytes(); ds.BitsAllocated = 8; ds.BitsStored = 8; ds.HighBit = 7
        ds['PixelData'].VR = 'OB'
    cases['8-bit'] = save('eight', edit(eight))

    for name, path in cases.items():
        r = json.loads(subprocess.run(['node', 'tests/dicom_cli.mjs', path, os.path.join(d, 'out')], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
        if not r['ok']: fails += 1; print(f'{name:28} FAIL {r["error"]}'); continue
        refs = reference(path); worst = 0; ndiff = 0
        assert len(refs) == len(r['voi']), (len(refs), r['voi'])
        for k, ref in enumerate(refs):
            js = np.fromfile(os.path.join(d, f'out.{k}.raw'), np.uint8).reshape(ref.shape)
            diff = np.abs(js.astype(int) - ref.astype(int)); worst = max(worst, int(diff.max())); ndiff += int((diff > 0).sum())
        ok = worst == 0; fails += not ok
        print(f'{name:28} {"ok  " if ok else "FAIL"} VOI options={len(refs)} max|diff|={worst} differing px={ndiff} invert={r["invert"]} sex={r["info"]["patientSex"]}')

    # JPEG Baseline is decoded by the browser's own JPEG decoder, so Node can only confirm a clean error here.
    # The variant is written out (argv[2]) for tests/e2e.mjs, which compares the browser decode with Pillow's.
    import io
    from PIL import Image
    from pydicom.encaps import encapsulate
    ds = pydicom.dcmread(cases['8-bit']); buf = io.BytesIO(); Image.fromarray(ds.pixel_array).save(buf, 'JPEG', quality=95)
    ds.PixelData = encapsulate([buf.getvalue()]); ds.file_meta.TransferSyntaxUID = JPEGBaseline8Bit; ds['PixelData'].VR = 'OB'
    pj = sys.argv[2] if len(sys.argv) > 2 else os.path.join(d, 'jpg.dcm'); ds.save_as(pj)
    r = json.loads(subprocess.run(['node', 'tests/dicom_cli.mjs', pj, os.path.join(d, 'out')], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
    print(f'{"JPEG baseline (in Node)":28} -> {"decoded" if r["ok"] else r["name"] + ": " + r["error"]}')
print('PASS' if not fails else f'FAIL ({fails})'); sys.exit(fails > 0)
