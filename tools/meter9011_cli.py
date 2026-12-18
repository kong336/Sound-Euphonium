import sys, os, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'meter9011'))
import cv2
import reference_9011 as R9
rec = R9.MeterRecognizer(asset_path=os.path.join(HERE, 'meter9011', 'deli_9011_200.png'))
for p in sys.argv[1:]:
    im = cv2.imread(p)
    try:
        f = rec.recognize_frame(im)
        print(json.dumps(dict(ok=bool(f.dial_ok), t=f.temp_raw, h=f.humidity_raw, inl=int(f.inliers), why=f.reason)))
    except Exception as e:
        print(json.dumps(dict(ok=False, why=repr(e)[:80])))
    sys.stdout.flush()
