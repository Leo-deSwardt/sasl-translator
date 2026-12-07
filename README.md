# Seeing Speech: a South African Sign Language translator

Real-time South African Sign Language (SASL) fingerspelling recognition from a webcam, and a 3D hand that signs typed words back. It runs offline on one laptop: no gloves, no cloud, just a webcam.

Built as our final-year team project for ITPPA3 Python Robotics at Eduvos (2026).

## Why

SASL became South Africa's 12th official language in 2023, and roughly 600 000 Deaf South Africans use it as their first language. Sign language recognition exists for American, Chinese and Arabic sign language, but almost nothing exists for SASL, and there was no public SASL dataset big enough to train a model on. So we recorded our own.

## What it does

**Sign to text.** The webcam watches your hand. The system reads the letter you are forming, waits until it is sure, and builds the letters into words on screen.

**Text to sign.** Type a word and a rigged 3D hand fingerspells it back, one letter at a time. The hand is posed and drawn by our own code, frame by frame.

It covers the 26-letter manual alphabet (including the moving letters H, J, P and Z) and six whole-word signs: HELLO, GOODBYE, PLEASE, THANK YOU, YES and NO.

## How it works

### Recognition: from camera to letter in four steps
1. **Watch**: one second of video is kept in a rolling buffer.
2. **Compress**: nine frames from that second are tiled into one 3x3 picture (`motion.py`). A held letter gives nine similar cells and a moving letter gives nine different ones, so a still-image classifier can "see" movement.
3. **Classify**: a YOLO11 image classifier (Ultralytics) scores all 33 classes (letters, words and "nothing").
4. **Commit**: `speller.py` smooths the predictions and only accepts a letter once it holds steady, then ends a word after a short pause.

### Data and training
- `capture.py` records signs from the webcam into `data/<signer>/<sign>/`, with keys to step through signs, undo and record moving signs.
- `prepare.py` builds the training and validation sets, drops near-duplicate frames, balances rare signs against the alphabet and adds small rotations and shifts.
- `train.py` fine-tunes `yolo11s-cls` and writes a per-sign accuracy report and confusion matrix.

### The 3D hand
- Each letter is a short animation of a rigged hand made in Blender and exported as glTF (`.glb`).
- `gltf.py` reads the binary glTF file directly: the mesh, skin weights, skeleton and animation channels.
- Every bone is posed by walking the skeleton and multiplying the joint matrices (forward kinematics, the same maths as moving a robot arm), then the mesh is skinned, projected and shaded 25 times a second (`display.py`).

## Results

We test on a person the model has never seen. All of one signer's recordings are held out of training and used only for validation, because a random split of the same people's photos makes the numbers look far better than real use.

| | Accuracy on an unseen signer |
|---|---|
| Top-1 | **73%** after 10 epochs (peak 80%) |
| Top-5 | **95%** |

![Confusion matrix on the held-out signer](docs/confusion_matrix.png)

Most letters are recognised well. The weak spots are letters that look alike from the front (C, F, S and K), and the moving signs, which had far fewer recordings than the static letters. More signers and more recordings of the moving signs are the clearest next steps.

![Training curves](docs/training_results.png)

## What it does not do

This is a proof of concept. It does not handle full signed conversation, facial expression and body grammar, or two-handed signs, and it is not a replacement for an interpreter. Fingerspelling is a small part of SASL, used mostly for names and places.

## Running it

```bash
pip install -r requirements.txt

python capture.py    # record signs for SIGNER (set in config.py), then repeat for VAL_SIGNER
python prepare.py    # build dataset/train and dataset/val
python train.py      # fine-tune YOLO and save models/sasl.pt
python app.py        # Read signs (Tab switches to Type to sign)
```

Settings such as the camera, the signer names, the grid size and the training options are in `config.py`. Letters and words to train are listed in `letters.txt` and `words.txt`.

Not included in this repository:
- **The recordings and dataset**: they are photos of our team's hands.
- **The trained model**: train your own with the steps above (about 11 MB).
- **The 3D letter models**: put one `.glb` per letter (for example `A.glb`) in `assets/letters/` to use Type to sign.

## Project layout

```
app.py        desktop window (PySide6): Read signs and Type to sign modes
capture.py    record training data from the webcam
motion.py     tile a second of video into one 3x3 motion grid
prepare.py    build balanced train and validation sets
train.py      fine-tune YOLO and write the accuracy report
speller.py    turn steady predictions into letters and words
gltf.py       glTF loader, skinning and forward kinematics
display.py    play and draw the fingerspelling animations
config.py     all settings in one place
```

## Team

Matthew Good · Bryan Maart · Mohammed Akhtarul Kabir · Leo de Swardt · Jesse Henkel

My part focused on the webcam data pipeline, training the YOLO classifier and the glTF hand renderer.
