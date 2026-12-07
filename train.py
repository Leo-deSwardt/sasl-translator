#Train the SASL data on the dataset.

import csv
import shutil
from collections import Counter

import config


def evaluate(model):
    images = sorted((config.DATASET_DIR / 'val').glob('*/*.jpg'))
    labels = sorted({p.parent.name for p in images})
    if not images:
        raise ValueError('No validation images found. Run prepare.py first.')

    rows = []
    for start in range(0, len(images), 32):
        batch = images[start:start + 32]
        results = model.predict([str(p) for p in batch], imgsz=config.IMGSZ,
                                verbose=False)
        for path, result in zip(batch, results):
            predicted = result.names[int(result.probs.top1)]
            confidence = float(result.probs.top1conf)
            rows.append((path.parent.name, predicted, confidence))

    labels = sorted(set(labels) | {pred for _, pred, _ in rows})
    matrix = Counter((true, pred) for true, pred, _ in rows)
    total = len(rows)
    correct = sum(true == pred for true, pred, _ in rows)
    lines = [f'Validation signer: {config.VAL_SIGNER}',
             f'Validation images: {total}',
             f'Overall accuracy: {correct / total:.1%}', '']

    per_class = []
    lines.append('Sign             Images   Correct   Accuracy   Unsure')
    for sign in labels:
        samples = [(pred, conf) for true, pred, conf in rows if true == sign]
        if not samples:
            continue
        right = sum(pred == sign for pred, _ in samples)
        unsure = sum(conf < config.CONFIDENCE_THRESHOLD for _, conf in samples)
        accuracy = right / len(samples)
        if sign != config.BLANK_SIGN:
            per_class.append(accuracy)
        lines.append(f'{sign:<16} {len(samples):>5} {right:>9} {accuracy:>9.1%} {unsure:>8}')

    if per_class:
        lines.insert(3, f'Mean per-sign accuracy (excluding blank): {sum(per_class)/len(per_class):.1%}')

    mistakes = [(count, true, pred) for (true, pred), count in matrix.items()
                if true != pred]
    lines.extend(['', 'Most common mistakes:'])
    lines.extend(f'  {true} -> {pred}: {count}'
                 for count, true, pred in sorted(mistakes, reverse=True)[:12])

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / 'accuracy.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with (config.RESULTS_DIR / 'confusion.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['true'] + labels)
        for true in labels:
            writer.writerow([true] + [matrix[true, pred] for pred in labels])
    print('\n'.join(lines))


def train():
    from ultralytics import YOLO

    train_images = list((config.DATASET_DIR / 'train').glob('*/*.jpg'))
    val_images = list((config.DATASET_DIR / 'val').glob('*/*.jpg'))
    if not train_images or not val_images:
        print('Training and validation images are required. Run python prepare.py first.')
        return False

    # The two halves have to hold the same signs, and this refuses to train
    # when they do not.
    #
    # Ultralytics builds the validation class list from the folders it finds,
    # so a mismatch leaves the two lists different lengths. The indices then
    # shift against each other and every validation answer after the first
    # missing sign is scored against the wrong label. It mentions this in one
    # line among hundreds and carries on training, and the accuracy it reports
    # afterwards is meaningless. Worse, early stopping uses that number to
    # decide which epoch was best, so the saved model is chosen on it too.
    #
    # It has caught two different faults already: signs the held out person
    # never recorded, and a run started while prepare.py was still writing,
    # which trained on the two letters that happened to be finished.
    train_signs = {p.parent.name for p in train_images}
    val_signs = {p.parent.name for p in val_images}

    if train_signs != val_signs:

        print()
        print('The dataset is not consistent, so training would measure')
        print('nothing. Run python prepare.py and let it finish.')
        print()
        print('  training has %d signs, validation has %d'
              % (len(train_signs), len(val_signs)))

        only_train = sorted(train_signs - val_signs)
        only_val = sorted(val_signs - train_signs)

        if only_train:
            print('  training only:  ', ', '.join(only_train))
        if only_val:
            print('  validation only:', ', '.join(only_val))

        print()
        return False

    # A picture that is there but empty is one prepare.py was still writing.
    empty = [p for p in train_images if p.stat().st_size == 0]

    if empty:
        print()
        print('%d training pictures are empty, which means prepare.py was'
              % len(empty))
        print('still writing when this started. Let it finish, then run again.')
        print('  for example:', empty[0])
        print()
        return False

    print(f'Training: {len(train_images)} images; validation: {len(val_images)} images')
    print(f'Signs: {len(train_signs)}')
    print(f'Validation signer: {config.VAL_SIGNER}')

    model = YOLO(config.BASE_MODEL)
    model.train(data=str(config.DATASET_DIR), epochs=config.EPOCHS,
                batch=config.BATCH_SIZE, imgsz=config.IMGSZ, name='sasl',
                **config.AUGMENTATION, **config.TRAIN_EXTRAS)

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model.trainer.best, config.MODEL_PATH)
    print('Best model saved to:', config.MODEL_PATH)

    evaluate(YOLO(str(config.MODEL_PATH)))
    return True


if __name__ == '__main__':
    raise SystemExit(0 if train() else 1)
