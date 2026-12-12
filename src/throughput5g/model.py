"""Shared MLP architecture with configurable initialization, regularization, and optimizer."""
import tensorflow as tf
from tensorflow import keras


def build(input_dim, condition, seed, steps):
    keras.utils.set_random_seed(seed)
    initializers = {"glorot": keras.initializers.GlorotUniform, "he": keras.initializers.HeNormal}
    initializer = initializers[condition["initializer"]]
    regularizer = keras.regularizers.L2(condition["l2"]) if condition["l2"] else None
    model = keras.Sequential([keras.Input((input_dim,))])
    for index, units in enumerate([64, 32]):
        model.add(keras.layers.Dense(units, activation="relu", kernel_initializer=initializer(seed=seed+index),
                                     kernel_regularizer=regularizer))
        if condition["dropout"]:
            model.add(keras.layers.Dropout(condition["dropout"], seed=seed+index+10))
    model.add(keras.layers.Dense(1, kernel_initializer=keras.initializers.GlorotUniform(seed=seed+20)))
    lr = condition["learning_rate"]
    if condition["schedule"] == "cosine":
        lr = keras.optimizers.schedules.CosineDecay(lr, steps, alpha=.1)
    elif condition["schedule"] == "exponential":
        lr = keras.optimizers.schedules.ExponentialDecay(lr, steps, decay_rate=.1)
    elif condition["schedule"] != "constant":
        raise ValueError("Unknown learning-rate schedule")
    if condition["optimizer"] == "rmsprop":
        optimizer = keras.optimizers.RMSprop(learning_rate=lr, momentum=condition["momentum"])
    elif condition["optimizer"] == "adam":
        optimizer = keras.optimizers.Adam(learning_rate=lr)
    else:
        raise ValueError("Unknown optimizer")
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model
