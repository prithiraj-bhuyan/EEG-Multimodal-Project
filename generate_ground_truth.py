"""
Generate ground truth CSV for Kaggle competition.

Run this script on the cluster where BIDS data is accessible.
Outputs:
  - ground_truth.csv   : upload this as the Kaggle solution file
  - sample_submission.csv : share this with competing teams as a template
"""

import os
import pandas as pd

# ── Config (same as Final.ipynb) ──────────────────────────────────────────────
BIDS_ROOT      = '/ocean/projects/cis250019p/gandotra/11785-gp-eeg/ds005589'
CAPTIONS_FILE  = '/ocean/projects/cis250019p/gandotra/11785-gp-eeg/captions.txt'

ALL_SUBJECTS   = ['sub-02', 'sub-03', 'sub-05', 'sub-09', 'sub-14', 'sub-15',
                  'sub-17', 'sub-19', 'sub-20', 'sub-23', 'sub-24', 'sub-28', 'sub-29']
TEST_SESSIONS  = ['ses-05']
RUNS           = ['01', '02', '03', '04']


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_captions(captions_path):
    """Returns {image_base_name: (category, caption)}"""
    captions_dict = {}
    with open(captions_path, 'r') as f:
        lines = f.readlines()
    # skip header if present
    start = 1 if lines[0].startswith('#') or 'caption' in lines[0].lower() else 0
    for line in lines[start:]:
        parts = line.strip().split('\t')
        if len(parts) < 4:
            continue
        _, category, img_name, caption = parts[0], parts[1], parts[2], parts[3]
        base = os.path.splitext(img_name)[0]
        captions_dict[base] = (category.strip(), caption.strip())
    return captions_dict


def get_base_name(filepath):
    return os.path.splitext(os.path.basename(filepath))[0]


# ── Build ground truth rows ───────────────────────────────────────────────────
captions_dict = load_captions(CAPTIONS_FILE)

# Sorted so indices are consistent with Final.ipynb
category_to_idx = {cat: i for i, cat in
                   enumerate(sorted(set(c for c, _ in captions_dict.values())))}
idx_to_category = {v: k for k, v in category_to_idx.items()}

print("Category mapping (20 classes):")
for cat, idx in sorted(category_to_idx.items(), key=lambda x: x[1]):
    print(f"  {idx:2d}  {cat}")
print()

rows = []
for sub in sorted(ALL_SUBJECTS):
    for ses in TEST_SESSIONS:
        for run in RUNS:
            session_path = os.path.join(BIDS_ROOT, sub, ses)
            csv_path = os.path.join(session_path,
                                    f"{sub}_{ses}_task-lowSpeed_run-{run}_image.csv")
            npy_path = os.path.join(session_path,
                                    f"{sub}_{ses}_task-lowSpeed_run-{run}_1000Hz.npy")

            if not (os.path.exists(csv_path) and os.path.exists(npy_path)):
                continue

            try:
                csv_data = pd.read_csv(csv_path)
            except Exception as e:
                print(f"  Skipping {csv_path}: {e}")
                continue

            for i, row in csv_data.iterrows():
                img_base = get_base_name(row['FilePath'])
                if not img_base:
                    continue
                category, _ = captions_dict.get(img_base, (None, None))
                if not category:
                    continue

                trial_id = f"{sub}_{ses}_run-{run}_{i}"
                rows.append({
                    'Id':             trial_id,
                    'Category':       category_to_idx[category],   # integer 0-19
                    'CategoryName':   category,                     # human-readable
                })

print(f"Total test trials found: {len(rows)}")

# ── Write CSVs ────────────────────────────────────────────────────────────────
gt_df = pd.DataFrame(rows)

# ground_truth.csv — upload to Kaggle as the solution
gt_df[['Id', 'Category']].to_csv('ground_truth.csv', index=False)
print("Saved: ground_truth.csv")

# sample_submission.csv — share with teams as a template (all predictions = 0)
sample_df = gt_df[['Id']].copy()
sample_df['Category'] = 0
sample_df.to_csv('sample_submission.csv', index=False)
print("Saved: sample_submission.csv")

# Optional: also save with category names for human inspection
gt_df.to_csv('ground_truth_with_names.csv', index=False)
print("Saved: ground_truth_with_names.csv  (not for Kaggle upload, just for reference)")

print("\nFirst 5 rows of ground_truth.csv:")
print(gt_df[['Id', 'Category']].head())
