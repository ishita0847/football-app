from pathlib import Path
import cv2
import sys

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

print("=" * 55)
print("YuNet + SFace Model Verification")
print("=" * 55)

print("\nOpenCV version:", cv2.__version__)

for path in [YUNET_PATH, SFACE_PATH]:
    if not path.exists():
        print(f"ERROR: Model not found: {path}")
        sys.exit(1)

    print(f"\nFound: {path.name}")
    print(f"Size: {path.stat().st_size / (1024 * 1024):.2f} MB")

try:
    print("\nLoading YuNet...")
    detector = cv2.FaceDetectorYN.create(
        str(YUNET_PATH),
        "",
        (320, 320),
        0.9,
        0.3,
        5000
    )
    print("SUCCESS: YuNet loaded.")

    print("\nLoading SFace...")
    recognizer = cv2.FaceRecognizerSF.create(
        str(SFACE_PATH),
        ""
    )
    print("SUCCESS: SFace loaded.")

    print("\n" + "=" * 55)
    print("RESULT: BOTH MODELS LOADED SUCCESSFULLY")
    print("=" * 55)

except cv2.error as error:
    print("\nMODEL LOADING FAILED")
    print(error)
    sys.exit(1)
