import os
import random
import shutil

train_dir = 'train'
test_dir = 'test'
num_test_images = 100

os.makedirs(test_dir, exist_ok=True)

for category in os.listdir(train_dir):
    category_path = os.path.join(train_dir, category)
    if not os.path.isdir(category_path):
        continue

    images = [f for f in os.listdir(category_path) if os.path.isfile(os.path.join(category_path, f))]
    test_images = random.sample(images, num_test_images)

    test_category_path = os.path.join(test_dir, category)
    os.makedirs(test_category_path, exist_ok=True)

    for img in test_images:
        src = os.path.join(category_path, img)
        dst = os.path.join(test_category_path, img)
        shutil.move(src, dst)