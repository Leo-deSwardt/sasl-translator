#Shared settings for SASL capture, training, recognition and 3D display
from pathlib import Path

# Signers: use different people for training and validation.
# capture.py saves under data/<SIGNER>/<sign>/, and prepare.py keeps VAL_SIGNER
# out of training so accuracy is measured on someone the model has never seen.
SIGNER = "signer_a"
VAL_SIGNER = "signer_b"

# Files and folders
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "sasl.pt"
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets" / "letters"
LETTERS_FILE = ROOT / "letters.txt"
WORDS_FILE = ROOT / "words.txt"

# Camera
CAMERA_INDEX = 0
ROI_SIZE = 600
GRID = 3
MOTION_SECONDS = 1.0

# Capture 
TARGET = 150
MOTION_TARGET = 60
CAPTURE_EVERY = 8
CAPTURE_DIFFERENT = 2.0
BLANK_SIGN = "NOTHING"
STILL_JITTER = 0.0005  #Makes still images appear to have slight motion when converted to a grid

# Dataset preparation
THIN = 8.0
# How many training pictures to aim for per sign. 0 keeps VARIANTS copies of
# everything instead.
#
# Left alone, the alphabet drowns the rest. Measured on the captured data: a
# letter had around 700 pictures, HELLO had 44 and J had 69, so after four
# copies each the letters held twenty times what the moving signs did. The
# model has little reason to learn a class it meets once for every twenty of
# another, and it did not: J and Z scored 0% while the letters around them
# scored 80 and 90.
#
# Copies are not new information. A sign with 44 originals is still thin
# however many times it is rotated, and the honest fix is recording more of
# it. This only stops a class being ignored for being rare on top of small.
BALANCE_TO = 1600

# The most copies any one picture may be turned into, however scarce its sign.
# Beyond about a dozen the copies are so alike that they teach nothing and
# only make the epoch longer.
MAX_VARIANTS = 12

VARIANTS = 4
GRID_DEGREES = 12.0
GRID_SCALE = 0.15
GRID_SHIFT = 0.05

# YOLO training
BASE_MODEL = "yolo11s-cls.pt"
EPOCHS = 10
BATCH_SIZE = 16
IMGSZ = 640
AUGMENTATION = {
    "fliplr": 0.0, "flipud": 0.0,
    "degrees": 0.0, "translate": 0.0, "scale": 0.0,
    "hsv_h": 0.02, "hsv_s": 0.70, "hsv_v": 0.45,
    "erasing": 0.0,
}
TRAIN_EXTRAS = {
    "auto_augment": None,
    "patience": 30,
    "cos_lr": True,
    "dropout": 0.2,
    "pretrained": True,
    "optimizer": "AdamW",
    "lr0": 0.0002,

    # Blend pairs of training pictures, and their labels with them.
    #
    # Aimed at the memorising. The training loss reached 0.0002 by epoch 37
    # while validation sat at a fifth, which is a model that has learned the
    # pictures rather than the signs. Mixup makes an individual picture much
    # harder to memorise, because the thing being learned is never quite that
    # picture again.
    #
    # Ultralytics takes this already and has been leaving it at 0.
    "mixup": 0.2,
}

# Live recognition and spelling
CONFIDENCE_THRESHOLD = 0.6
PREDICT_EVERY = 2
SMOOTHING = 6
COMMIT_FRAMES = 8
RELEASE_FRAMES = 4
WORD_GAP_SECONDS = 2.0

# 3D sign display
ANIMATION_NAME = None
SIGN_MOMENTS = {
    # Empty on purpose. These were needed when the files carried several
    # accumulated takes and started already holding the sign. Re-exported from
    # Blender with the scene's evaluated animation, one per file, the
    # automatic choice finds the right moment on its own.
}

# Which hand a sign is made with, when the automatic choice reads it
# wrongly. Handedness is per file, not per character model: D and I come
# from the same figure as H, R, S and T and sign with the other hand.
#
# Name anything that looks wrong, for example "V": "right".
HAND_FOR = {
    # Empty, and tested that way. Forcing U, V, W, X and Y to the right hand
    # draws the idle arm hanging at the figure's side: those models really do
    # sign with the left hand, and the automatic choice reads them correctly.
    #
    # If one of them looks mirrored rather than wrong, that is handedness
    # rather than the wrong hand, and switching hands cannot fix it. See
    # MIRROR_LEFT_HANDED below.
} 
# Flip the picture for a sign the model makes with its left hand, so every
# letter reads as a right handed signer.
#
# Worth having because the recogniser is right handed throughout: capture
# mirrors the camera and fliplr stays at 0 precisely so a right hand is never
# confused with a left one. A left handed letter shown beside that teaches the
# mirror image of what the model expects.
#
# This does not change which hand is drawn, only which way round it reads.
MIRROR_LEFT_HANDED = True

FOCUS_ON_HAND = True
SIGNING_HAND = "auto"   # "auto", "right" or "left". auto follows the moving hand
RENDER_SIZE = 480
PLAYBACK_FPS = 25
LETTER_PAUSE = 0.35


def _read_list(path):
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")]


def load_letters():
    return _read_list(LETTERS_FILE)


def load_words():
    return _read_list(WORDS_FILE)


def load_signs():
    signs = load_letters() + load_words()
    if BLANK_SIGN:
        signs.append(BLANK_SIGN)
    return signs


def is_moving(sign):
    return sign in load_words()


def target_for(sign):
    return MOTION_TARGET if is_moving(sign) else TARGET


if __name__ == "__main__":
    print(f"Signer: {SIGNER} | Validation signer: {VAL_SIGNER}")
    print(f"Grid: {GRID}x{GRID} | Window: {MOTION_SECONDS}s")
    print(f"Letters: {len(load_letters())} | Moving signs: {len(load_words())}")
    print(f"Total classes: {len(load_signs())} | Data: {DATA_DIR}")
