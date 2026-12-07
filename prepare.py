#Build YOLO training and validation folders from captured SASL data and creates a folder dataset.
#Also has detection for near-duplicate images.

import shutil
import cv2
import numpy as np

import config
import motion


def thumbnail(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (24, 24)).astype(np.float32)


def build():
    images = sorted(config.DATA_DIR.glob('*/*/*.jpg'))
    val_signer = config.VAL_SIGNER.strip().lower()

    if not images or not val_signer:
        print('No captured images, or VAL_SIGNER is not set.')
        return False

    signers = {path.parent.parent.name.lower() for path in images}
    if val_signer not in signers or len(signers) < 2:
        print('Record at least two signers, including VAL_SIGNER:', val_signer)
        return False

    known_signs = set(config.load_signs())
    unknown = sorted({p.parent.name for p in images} - known_signs)
    if unknown:
        print('Warning: unlisted sign folders:', ', '.join(unknown))

    # Only signs the held out person has also recorded.
    #
    # Ultralytics builds the validation class list from the folders it finds
    # there, so a sign with training images but no validation ones leaves the
    # two lists different lengths. The indices then shift against each other
    # and every validation answer after the first missing sign is scored
    # against the wrong label. It says so, in one line among hundreds:
    #
    #   ERROR val: found 3590 images in 28 classes (requires 31 classes)
    #
    # and carries on. The accuracy it prints afterwards is meaningless, and
    # worse, early stopping uses it to decide which epoch was best, so the
    # model that gets saved is chosen on a corrupted score.
    #
    # A sign nobody has validation images for cannot be measured anyway, so
    # dropping it costs nothing that was not already lost.
    val_signs = {p.parent.name for p in images
                 if p.parent.parent.name.lower() == val_signer}

    train_signs = {p.parent.name for p in images
                   if p.parent.parent.name.lower() != val_signer}

    usable = val_signs & train_signs

    dropped_no_val = sorted(train_signs - val_signs)
    dropped_no_train = sorted(val_signs - train_signs)

    if dropped_no_val:
        print()
        print('Left out, because', val_signer, 'has not recorded them, so')
        print('they cannot be measured:', ', '.join(dropped_no_val))

    if dropped_no_train:
        print()
        print('Left out, because only', val_signer, 'has recorded them, so')
        print('nothing can learn them:', ', '.join(dropped_no_train))

    if dropped_no_val or dropped_no_train:
        print()
        print('Record those from the missing side to put them back in.')

    if not usable:
        print('No sign has both training and validation images.')
        return False

    images = [p for p in images if p.parent.name in usable]

    if config.DATASET_DIR.exists():
        shutil.rmtree(config.DATASET_DIR)

    rng = np.random.default_rng(0)
    last_kept = {}
    counts = {}
    skipped = 0

    # First pass: copy the held out person's pictures, and work out which of
    # everybody else's survive thinning. Nothing is written for training yet,
    # because how many copies each one deserves depends on how many its sign
    # ends up with, and that is not known until the thinning is done.
    keeping = {}

    for path in images:
        signer = path.parent.parent.name
        sign = path.parent.name
        group = 'val' if signer.lower() == val_signer else 'train'
        counts.setdefault(sign, {'train': 0, 'val': 0})

        if group == 'val':
            folder = config.DATASET_DIR / 'val' / sign
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, folder / f'{signer}_{path.name}')
            counts[sign]['val'] += 1
            continue

        image = cv2.imread(str(path))
        if image is None:
            print('Skipping unreadable image:', path)
            continue

        if config.THIN > 0:
            small = thumbnail(image)
            key = (signer.lower(), sign)
            previous = last_kept.get(key)
            if previous is not None and np.abs(small - previous).mean() < config.THIN:
                skipped += 1
                continue
            last_kept[key] = small

        keeping.setdefault(sign, []).append(path)

    # How many copies each sign gets.
    #
    # Left alone, the alphabet drowns the rest. Measured on the captured data:
    # a letter had around 700 pictures while HELLO had 44 and J had 69, so
    # after four copies each the letters held twenty times what the moving
    # signs did. The model has little reason to learn a class it meets once
    # for every twenty of another, and it did not: J and Z scored 0% while the
    # letters around them scored 80 or 90.
    #
    # So the scarce signs get more copies and the plentiful ones fewer, aiming
    # at BALANCE_TO pictures each. Copies are not new information, and a sign
    # with 44 originals is still thin however many times it is rotated, but it
    # stops the class being ignored for being rare on top of being small.
    target = getattr(config, 'BALANCE_TO', 0)
    most = getattr(config, 'MAX_VARIANTS', 12)

    copies = {}
    for sign, kept in keeping.items():
        if target > 0 and kept:
            copies[sign] = max(1, min(most, round(target / len(kept))))
        else:
            copies[sign] = max(1, config.VARIANTS)

    print()
    print('%-10s %7s %7s %7s' % ('sign', 'kept', 'copies', 'train'))
    for sign in sorted(copies):
        print('%-10s %7d %7d %7d'
              % (sign, len(keeping[sign]), copies[sign],
                 len(keeping[sign]) * copies[sign]))

    # Second pass: write the training pictures.
    for sign, kept in keeping.items():

        folder = config.DATASET_DIR / 'train' / sign
        folder.mkdir(parents=True, exist_ok=True)

        for path in kept:

            signer = path.parent.parent.name
            image = cv2.imread(str(path))

            if image is None:
                continue

            for i in range(copies[sign]):

                # The first copy is the picture as recorded, so nothing is
                # lost to augmentation.
                sample = image if i == 0 else motion.augment_grid(
                    image,
                    degrees=config.GRID_DEGREES,
                    scale=config.GRID_SCALE,
                    shift=config.GRID_SHIFT,
                    rng=rng,
                )

                output = folder / f'{signer}_{path.stem}-{i}.jpg'

                if cv2.imwrite(str(output), sample):
                    counts[sign]['train'] += 1

    print('\nDataset:', config.DATASET_DIR)
    print('Validation signer:', val_signer)
    print('Near-duplicates skipped:', skipped)
    print(f'{"Sign":<16}{"Train":>8}{"Val":>8}')
    for sign, count in sorted(counts.items()):
        print(f'{sign:<16}{count["train"]:>8}{count["val"]:>8}')

    missing = [sign for sign, count in counts.items()
               if count['train'] == 0 or count['val'] == 0]
    if missing:
        print('Warning: signs missing training or validation samples:', ', '.join(sorted(missing)))

    total_train = sum(c['train'] for c in counts.values())
    total_val = sum(c['val'] for c in counts.values())
    print(f'Total: {total_train} training, {total_val} validation images')
    return total_train > 0 and total_val > 0 and not missing


if __name__ == '__main__':
    raise SystemExit(0 if build() else 1)
