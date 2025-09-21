import cv2 as cv
import numpy as np
import torch
from torchvision import transforms
from torchvision.models import VGG13_BN_Weights, vgg13_bn
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def save_img(image, path):
    # Push to CPU, convert from (1, 3, H, W) into (H, W, 3)
    image = image[0].permute(1, 2, 0)
    image = image.clamp(min=0, max=1)
    image = (image * 255).cpu().detach().numpy().astype(np.uint8)
    # opencv expects BGR (and not RGB) format
    cv.imwrite(path, image[:, :, ::-1])


def main():
    model = vgg13_bn(VGG13_BN_Weights.IMAGENET1K_V1).to(DEVICE)
    print(model)
    for label in [0, 12, 954]:
        image = torch.randn(1, 224, 224, 3).to(DEVICE)
        image = (image * 8 + 128) / 255  # background color = 128,128,128
        image = image.permute(0, 3, 1, 2)
        image.requires_grad_()
        image = gradient_descent(image, model, lambda tensor: tensor[0, label].mean(),)
        save_img(image, f"./img_{label}.jpg")
        out = model(image)
        print(f"ANSWER_FOR_LABEL_{label}: {out.softmax(1)[0, label].item()}")


# DO NOT CHANGE ANY OTHER FUNCTIONS ABOVE THIS LINE FOR THE FINAL SUBMISSION


def normalize_and_jitter(img, step=32):
    # You should use this as data augmentation and normalization,
    # convnets expect values to be mean 0 and std 1
    dx, dy = np.random.randint(-step, step - 1, 2)
    return transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(
        img.roll(dx, -1).roll(dy, -2)
    )


def gradient_descent(input, model, loss, iterations=256):
    lr = 0.05 #learning coefficient (0.01, 0.05, 0.08, 0.1, 0.25, 0.5, 0.8 )
    decay=1e-4
    #x = input.clone().detach().to(DEVICE).requires_grad_(True)
    for iter in range(0,256):
        sigma = 2
        # Calculate kernel size (example using 3*sigma rule)
        kernel_size_val = int(sigma * 3 * 2 + 1) # Ensure odd and large enough
        if kernel_size_val % 2 == 0:
            kernel_size_val += 1 # Make it odd

        kernel_size = (kernel_size_val, kernel_size_val)
        x_aug = normalize_and_jitter(input)
        gaussian_blur_transform = transforms.GaussianBlur(kernel_size, sigma=(0.01, sigma)) #kernel_size=(5, 9),

        # Apply the blur to the tensor
        blurred_tensor = gaussian_blur_transform(x_aug)
        blurred_tensor = torch.clamp(blurred_tensor, min=0, max=1)
        out = model(blurred_tensor)
        loss_new = loss(out)
        # weight decay
        if decay > 0:
            loss_new = loss_new + decay * (input**2).sum()
        loss_new.backward()
        with torch.no_grad():
            blurred_grad = gaussian_blur_transform(input.grad)
            input -= lr *blurred_grad
        input.grad.zero_()
    return input  # IMPLEMENT ME


def forward_and_return_activation(model, input, module):
    """
    This function is for the extra credit. You may safely ignore it.
    Given a module in the middle of the model (like `model.features[20]`),
    it will return the intermediate activations.
    Try setting the modeul to `model.features[20]` and the loss to `tensor[0, ind].mean()`
    to see what intermediate activations activate on.
    """
    features = []

    def hook(model, input, output):
        features.append(output)

    handle = module.register_forward_hook(hook)
    model(input)
    handle.remove()

    return features[0]


if __name__ == "__main__":
    main()
