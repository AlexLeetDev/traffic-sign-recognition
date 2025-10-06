import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
import random

sample_dir = os.path.join("data", "Train", str(random.randint(0, 42)))
sample_images = os.listdir(sample_dir)

for img_name in random.sample(sample_images, 5):
    img_path = os.path.join(sample_dir, img_name)
    img = mpimg.imread(img_path)
    plt.imshow(img)
    plt.title(f"Class ID: {os.path.basename(sample_dir)}")
    plt.axis('off')
    plt.show()
