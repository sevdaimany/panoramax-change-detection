import kornia as K
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from einops import rearrange


def read_image_as_pilrgb(path_to_image):
    assert path_to_image is not None
    with open(path_to_image, "rb") as file:
        pil_image = Image.open(file).convert("RGB")
    return pil_image


def read_image_as_tensor(pil_image):
    image_as_tensor = pil_to_tensor(pil_image).float()
    return image_as_tensor


def normalise_image(img_as_tensor):
    imagenet_normalisation = K.enhance.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    img = rearrange(img_as_tensor, "c h w -> 1 c h w")
    img = imagenet_normalisation(img)
    return img.squeeze()
