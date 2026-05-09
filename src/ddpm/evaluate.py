import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from ddpm.data import DEFAULT_NORMALIZE, labels_to_multi_hot, load_condition_list, load_object_map
from ddpm.evaluator import evaluation_model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated i-CLEVR images with the provided evaluator.")
    parser.add_argument("--split", choices=["test", "new_test"], required=True)
    parser.add_argument("--images-dir", default="images")
    parser.add_argument("--objects-json", default="metadata/objects.json")
    parser.add_argument("--test-json", default="metadata/test.json")
    parser.add_argument("--new-test-json", default="metadata/new_test.json")
    parser.add_argument("--evaluator-checkpoint", default="checkpoint.pth")
    parser.add_argument("--save-txt", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required because evaluator.py calls .cuda().")

    object_to_idx = load_object_map(args.objects_json)
    json_path = args.test_json if args.split == "test" else args.new_test_json
    condition_lists = load_condition_list(json_path)
    split_dir = Path(args.images_dir) / args.split

    transform = transforms.Compose(
        [
            transforms.Resize((64, 64), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            DEFAULT_NORMALIZE,
        ]
    )
    image_tensors = []
    for idx in range(len(condition_lists)):
        path = split_dir / f"{idx:03d}.png"
        if not path.exists():
            raise FileNotFoundError(path)
        image_tensors.append(transform(Image.open(path).convert("RGB")))

    images = torch.stack(image_tensors).cuda()
    labels = torch.stack([labels_to_multi_hot(labels, object_to_idx) for labels in condition_lists]).cuda()
    model = evaluation_model(args.evaluator_checkpoint)
    accuracy = model.eval(images, labels)
    line = f"{args.split} accuracy: {accuracy:.6f}"
    print(line)

    save_txt = args.save_txt or str(Path(args.images_dir) / f"{args.split}_accuracy.txt")
    with open(save_txt, "w", encoding="utf-8") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
