import torch
import random


def convolution(image_tensor, filter, bias, stride, padding):
    dim1_add = torch.zeros(image_tensor.shape[0], padding, image_tensor.shape[2])
    image_tensor = image_tensor.cat([dim1_add, image_tensor, dim1_add], dim=1)
    dim2_add = torch.zeros(image_tensor.shape[0], image_tensor.shape[1], padding)
    image_tensor = image_tensor.cat([dim2_add, image_tensor, dim2_add], dim=2)
    divided_image_tensor = image_tensor.unfold(1, filter.shape[1], stride).unfold(
        2, filter.shape[2], stride
    )
    filter_product = divided_image_tensor * filter.unsqueeze(1).unsqueeze(2)
    return filter_product.sum(dim=(0, 3, 4)) + bias


def relu(image_tensor):
    return torch.where(image_tensor <= 0, 0, image_tensor)


def maxpooling(image_tensor, kernel_size, stride):
    divided_image_tensor = image_tensor.unfold(1, kernel_size, stride).unfold(
        2, kernel_size, stride
    )
    return divided_image_tensor.amax(dim=(3, 4))


def flatten(image_tensor):
    return image_tensor.reshape(-1)


def linear(features, W_fc, b_fc):
    return W_fc @ features + b_fc


def softmax(scores):
    scores = scores - torch.max(scores)
    exp_scores = torch.exp(scores)
    probabilities = exp_scores / exp_scores.sum()
    return probabilities


def he_initialization(shape):
    if len(shape) == 4:
        fan_in = shape[1] * shape[2] * shape[3]
    elif len(shape) == 2:
        fan_in = shape[1]
    std = (2.0 / fan_in) ** 0.5
    return torch.randn(shape) * std


def loss(probs, target):
    return -torch.log(probs[target])


def update(parameters, velocities):
    with torch.no_grad():
        for i, (parameter, velocity) in enumerate(zip(parameters, velocities)):
            if parameter.grad is None:
                continue
            new_velocity = (
                momentum_coefficient * velocity
                + (1 - momentum_coefficient) * parameter.grad
            )
            velocities[i] = new_velocity
            parameter.sub_(learning_rate * new_velocity)


def vgg16_block1(image_tensor, filters1, biases1, filters2, biases2):
    image_tensor = convolution(image_tensor, filters1, biases1, 1, 1)
    image_tensor = relu(image_tensor)
    image_tensor = convolution(image_tensor, filters2, biases2, 1, 1)
    image_tensor = relu(image_tensor)
    image_tensor = maxpooling(image_tensor, 2, 2)
    return image_tensor


def vgg16_block2(image_tensor, filters3, biases3, filters4, biases4):
    image_tensor = convolution(image_tensor, filters3, biases3, 1, 1)
    image_tensor = relu(image_tensor)
    image_tensor = convolution(image_tensor, filters4, biases4, 1, 1)
    image_tensor = relu(image_tensor)
    image_tensor = maxpooling(image_tensor, 2, 2)
    return image_tensor


def vgg16_block3(image_tensor, filters5, biases5, filters6, biases6, filters7, biases7):
    image_tensor = convolution(image_tensor, filters5, biases5, 1, 1)
    image_tensor = relu(image_tensor)
    image_tensor = convolution(image_tensor, filters6, biases6, 1, 1)
    image_tensor = relu(image_tensor)
    image_tensor = convolution(image_tensor, filters7, biases7, 1, 0)
    image_tensor = relu(image_tensor)
    image_tensor = maxpooling(image_tensor, 2, 2)
    return image_tensor


def vgg16_block4(
    image_tensor, filters8, biases8, filters9, biases9, filters10, biases10
):
    image_tensor = convolution(image_tensor, filters8, biases8, 1, 1)
    image_tensor = relu(image_tensor)
    image_tensor = convolution(image_tensor, filters9, biases9, 1, 1)
    image_tensor = relu(image_tensor)
    image_tensor = convolution(image_tensor, filters10, biases10, 1, 0)
    image_tensor = relu(image_tensor)
    image_tensor = maxpooling(image_tensor, 2, 2)
    return image_tensor


def vgg16_block5(
    image_tensor, filters11, biases11, filters12, biases12, filters13, biases13
):
    image_tensor = convolution(image_tensor, filters11, biases11, 1, 1)
    image_tensor = relu(image_tensor)
    image_tensor = convolution(image_tensor, filters12, biases12, 1, 1)
    image_tensor = relu(image_tensor)
    image_tensor = convolution(image_tensor, filters13, biases13, 1, 0)
    image_tensor = relu(image_tensor)
    image_tensor = maxpooling(image_tensor, 2, 2)
    return image_tensor


def vgg16_fc(image_tensor, W_1, b_1, W_2, b_2):
    image_tensor = flatten(image_tensor)
    image_tensor = linear(image_tensor, W_1, b_1)
    image_tensor = relu(image_tensor)
    image_tensor = linear(image_tensor, W_2, b_2)
    probabilities = softmax(image_tensor)
    return probabilities


if __name__ == "__main__":
    filters1 = he_initialization((64, 3, 3, 3))
    filters2 = he_initialization((64, 64, 3, 3))
    filters3 = he_initialization((128, 64, 3, 3))
    filters4 = he_initialization((128, 128, 3, 3))
    filters5 = he_initialization((256, 128, 3, 3))
    filters6 = he_initialization((256, 256, 3, 3))
    filters7 = he_initialization((256, 256, 1, 1))
    filters8 = he_initialization((512, 256, 3, 3))
    filters9 = he_initialization((512, 512, 3, 3))
    filters10 = he_initialization((512, 512, 1, 1))
    filters11 = he_initialization((512, 512, 3, 3))
    filters12 = he_initialization((512, 512, 3, 3))
    filters13 = he_initialization((512, 512, 1, 1))

    biases1 = torch.zeros(64)
    biases2 = torch.zeros(64)
    biases3 = torch.zeros(128)
    biases4 = torch.zeros(128)
    biases5 = torch.zeros(256)
    biases6 = torch.zeros(256)
    biases7 = torch.zeros(256)
    biases8 = torch.zeros(512)
    biases9 = torch.zeros(512)
    biases10 = torch.zeros(512)
    biases11 = torch.zeros(512)
    biases12 = torch.zeros(512)
    biases13 = torch.zeros(512)

    W_fc1 = he_initialization((1000, 25088))
    b_fc1 = torch.zeros(1000)

    W_fc2 = he_initialization((101, 1000))
    b_fc2 = torch.zeros(101)

    conv_filters = [
        filters1,
        filters2,
        filters3,
        filters4,
        filters5,
        filters6,
        filters7,
        filters8,
        filters9,
        filters10,
        filters11,
        filters12,
        filters13,
    ]
    conv_biases = [
        biases1,
        biases2,
        biases3,
        biases4,
        biases5,
        biases6,
        biases7,
        biases8,
        biases9,
        biases10,
        biases11,
        biases12,
        biases13,
    ]
    fc_weights = [W_fc1, W_fc2]
    fc_biases = [b_fc1, b_fc2]
    all_parameters = conv_filters + conv_biases + fc_weights + fc_biases
    for parameter in all_parameters:
        parameter.requires_grad_(True)

    learning_rate = 0.001
    momentum_coefficient = 0.9
    velocities = [torch.zeros_like(parameter) for parameter in all_parameters]

    for iteration in range(10):
        image_tensor = vgg16_block1(image_tensor)
        image_tensor = vgg16_block2(image_tensor)
        image_tensor = vgg16_block3(image_tensor)
        image_tensor = vgg16_block4(image_tensor)
        image_tensor = vgg16_block5(image_tensor)
        probabilities = vgg16_fc(image_tensor)
        res = loss(probabilities, target)
        for parameter in all_parameters:
            parameter.grad = None
        res.backward()
        update(all_parameters, velocities)
