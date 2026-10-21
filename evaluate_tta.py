# evaluate_tta.py
# Compare model accuracy with and without Test-Time Augmentation. (TTA)
# added 10/19
# updated and removed vertical flip 10/20

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# PATH HANDLING 
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

# CONFIG 
MODEL_PATH = "models/deepfake_xception.h5"
TEST_DIR = "data/test"
IMG_SIZE = 224
BATCH_SIZE = 16

# LOAD MODEL 
print(f"Loading model from {MODEL_PATH}...")
model = load_model(MODEL_PATH)
print("Model loaded.\n")


def load_image_arr(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = image.img_to_array(img) / 255.0
    return arr


def predict_no_tta(arr):
    batch = np.expand_dims(arr, axis=0)
    return float(model.predict(batch, verbose=0)[0][0])


def predict_with_tta(arr):
    variants = [
        arr,
        np.fliplr(arr),
    ]
    batch = np.stack(variants, axis=0)
    scores = model.predict(batch, verbose=0).flatten()
    return float(np.mean(scores))


def evaluate():
    # class_indices: {'deepfake': 0, 'real': 1}
    # So label 0 = deepfake, label 1 = real
    class_to_label = {"deepfake": 0, "real": 1}

    results = {
        "no_tta": {"correct": 0, "total": 0},
        "tta":    {"correct": 0, "total": 0},
        "disagreements": [],
    }

    for class_name, true_label in class_to_label.items():
        folder = os.path.join(TEST_DIR, class_name)
        if not os.path.isdir(folder):
            print(f"Warning: {folder} not found, skipping")
            continue

        files = [f for f in os.listdir(folder)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"Evaluating {class_name}: {len(files)} images")

        for i, fname in enumerate(files):
            img_path = os.path.join(folder, fname)
            arr = load_image_arr(img_path)

            # Predict both ways
            score_no_tta = predict_no_tta(arr)
            score_tta = predict_with_tta(arr)

            # Convert scores to predicted labels
            pred_no_tta = 1 if score_no_tta > 0.5 else 0
            pred_tta = 1 if score_tta > 0.5 else 0

            # Track correctness
            if pred_no_tta == true_label:
                results["no_tta"]["correct"] += 1
            if pred_tta == true_label:
                results["tta"]["correct"] += 1

            results["no_tta"]["total"] += 1
            results["tta"]["total"] += 1

            # Track disagreements (where TTA flipped the prediction)
            if pred_no_tta != pred_tta:
                results["disagreements"].append({
                    "file": fname,
                    "true": class_name,
                    "no_tta": "real" if pred_no_tta == 1 else "deepfake",
                    "tta": "real" if pred_tta == 1 else "deepfake",
                    "score_no_tta": score_no_tta,
                    "score_tta": score_tta,
                })

            # Progress
            if (i + 1) % 200 == 0:
                print(f"  ... {i + 1}/{len(files)}")

    # ---------- REPORT ----------
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    acc_no_tta = results["no_tta"]["correct"] / results["no_tta"]["total"]
    acc_tta = results["tta"]["correct"] / results["tta"]["total"]

    print(f"Without TTA: {acc_no_tta * 100:.2f}% "
          f"({results['no_tta']['correct']}/{results['no_tta']['total']})")
    print(f"With TTA:    {acc_tta * 100:.2f}% "
          f"({results['tta']['correct']}/{results['tta']['total']})")
    print(f"Difference:  {(acc_tta - acc_no_tta) * 100:+.2f}%")

    #  DISAGREEMENTS 
    print(f"\nDisagreements: {len(results['disagreements'])} images")

    helped = 0
    hurt = 0
    for d in results["disagreements"]:
        true = d["true"]
        correct_no_tta = (d["no_tta"] == true)
        correct_tta = (d["tta"] == true)
        if not correct_no_tta and correct_tta:
            helped += 1
        elif correct_no_tta and not correct_tta:
            hurt += 1

    print(f"TTA fixed:  {helped}")
    print(f"TTA broke:  {hurt}")

    if results["disagreements"]:
        print("\nSample of disagreements:")
        for d in results["disagreements"][:5]:
            print(f"  {d['file']} | true={d['true']} "
                  f"| no_tta={d['no_tta']} ({d['score_no_tta']:.3f}) "
                  f"| tta={d['tta']} ({d['score_tta']:.3f})")


if __name__ == "__main__":
    evaluate()