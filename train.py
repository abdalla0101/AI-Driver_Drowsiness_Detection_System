# Trains the eye CNN from scratch (eye_cnn.onnx is already included, so this is optional).
import argparse, io, os, random, re, urllib.request, zipfile
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

URL = "http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip"

parser = argparse.ArgumentParser()
parser.add_argument("--cap", type=int, default=1000, help="max images per person per class")
parser.add_argument("--epochs", type=int, default=8)
args = parser.parse_args()

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

if not os.path.exists("mrlEyes_2018_01.zip"):
    print("Downloading the dataset...")
    urllib.request.urlretrieve(URL, "mrlEyes_2018_01.zip")
zf = zipfile.ZipFile("mrlEyes_2018_01.zip")

# file names look like s0001_00123_0_1_1_0_1_01.png: person is s0001, the 5th number is 0 closed / 1 open
pattern = re.compile(r"s(\d+)_\d+_\d_\d_(\d)_\d_\d_\d+\.png")
by_person = {}
for name in zf.namelist():
    m = pattern.fullmatch(name.split("/")[-1])
    if m:
        key = (int(m.group(1)), int(m.group(2)))
        by_person.setdefault(key, []).append(name)

images, labels, people = [], [], []
for (person, state), names in sorted(by_person.items()):
    random.shuffle(names)
    for name in names[:args.cap]:
        img = Image.open(io.BytesIO(zf.read(name))).convert("L").resize((64, 64))
        images.append(np.asarray(img))
        labels.append(state)
        people.append(person)

images = torch.tensor(np.stack(images), dtype=torch.float32).div(255).unsqueeze(1)
labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
people = np.array(people)

# we split by person, not by image, so the test really is on faces the model never saw
ids = sorted(set(people.tolist()))
both = [p for p in ids if 0 < labels[people == p].mean() < 1]
random.shuffle(both)
test_people = both[:5]
val_people = both[5:10]

is_test = np.isin(people, test_people)
is_val = np.isin(people, val_people)
is_train = ~(is_test | is_val)
x_train, y_train = images[is_train], labels[is_train]
x_val, y_val = images[is_val], labels[is_val]
x_test, y_test = images[is_test], labels[is_test]
print("train", len(x_train), "validation", len(x_val), "test", len(x_test))


def block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))


model = nn.Sequential(
    block(1, 16),
    block(16, 32),
    block(32, 64),
    nn.Flatten(),
    nn.Linear(64 * 8 * 8, 128),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(128, 1),
)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


def accuracy(x, y):
    model.eval()
    with torch.no_grad():
        parts = [model(x[i:i + 512]) for i in range(0, len(x), 512)]
        pred = torch.cat(parts) > 0
    return (pred.float() == y).float().mean().item()


best_acc = 0
best_weights = None
for epoch in range(1, args.epochs + 1):
    model.train()
    order = torch.randperm(len(x_train))
    for i in range(0, len(order), 128):
        batch = order[i:i + 128]
        x = x_train[batch]
        bright = 1 + 0.4 * (torch.rand(len(x), 1, 1, 1) - 0.5)
        shift = 0.2 * (torch.rand(len(x), 1, 1, 1) - 0.5)
        x = (x * bright + shift).clamp(0, 1)
        loss = loss_fn(model(x), y_train[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    val_acc = accuracy(x_val, y_val)
    print(f"epoch {epoch}/{args.epochs}  loss {loss.item():.3f}  validation accuracy {val_acc:.3f}")
    if val_acc > best_acc:
        best_acc = val_acc
        best_weights = {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_weights)

print(f"TEST accuracy on {len(test_people)} new people: {accuracy(x_test, y_test):.3f}")

model.eval()
torch.onnx.export(model, torch.zeros(1, 1, 64, 64), "my_eye_cnn.onnx", input_names=["x"],
                  output_names=["logit"], dynamic_axes={"x": {0: "b"}}, opset_version=17, dynamo=False)
print("Saved my_eye_cnn.onnx")
