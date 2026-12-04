import json
from pathlib import Path

import pandas as pd


RESULT_FILE = Path("/home/lzy/data1/workdir/COVIS/ConOVSIS/results.txt")
ANNOTATION_DIR = Path("/home/lzy/data1/workdir/COVIS/dataset/covis/annotations")


def load_categories(annotation_file):
    with annotation_file.open("r", encoding="utf-8") as f:
        return {normalize_name(category["name"]) for category in json.load(f)["categories"]}


def normalize_name(name):
    return name.strip().lower()


def load_results(txt_file):
    data = []
    with txt_file.open("r", encoding="utf-8") as f:
        for line in f:
            parts = [x.strip() for x in line.split("|") if x.strip()]
            if len(parts) >= 4:
                category = parts[0]
                try:
                    data.append([category, normalize_name(category), float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError:
                    print(f"转换数值失败，跳过该行：{line}")
    return pd.DataFrame(data, columns=["category", "category_norm", "AP", "AP50", "AP75"])


def print_metrics(name, df):
    print("\n")
    print(f"{name}:")
    print("num classes:", len(df))
    print("mAP:", df["AP"].mean())
    print("mAP50:", df["AP50"].mean())
    print("mAP75:", df["AP75"].mean())


def main():
    train_classes = load_categories(ANNOTATION_DIR / "instances_train.json")
    val_classes = load_categories(ANNOTATION_DIR / "instances_val.json")
    seen_classes = val_classes & train_classes
    unseen_classes = val_classes - train_classes

    df = load_results(RESULT_FILE)
    print(df)
    result_classes = set(df["category_norm"])

    print("\nClass set sizes:")
    print("Train classes:", len(train_classes))
    print("Val classes:", len(val_classes))
    print("Seen classes in val:", len(seen_classes))
    print("Unseen classes in val:", len(unseen_classes))

    missing_val_classes = sorted(val_classes - result_classes)
    extra_result_classes = sorted(result_classes - val_classes)
    if missing_val_classes:
        print("\nMissing val classes in results:")
        print(missing_val_classes)
    if extra_result_classes:
        print("\nResult classes not in val:")
        print(extra_result_classes)

    
    print_metrics("Seen Class", df[df["category_norm"].isin(seen_classes)])
    print_metrics("Unseen Class", df[df["category_norm"].isin(unseen_classes)])
    print_metrics("Val Class", df[df["category_norm"].isin(val_classes)])


if __name__ == "__main__":
    main()
