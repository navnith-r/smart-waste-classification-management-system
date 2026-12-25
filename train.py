from pathlib import Path
import tensorflow as tf

# Dataset folder must contain train/ and validation/ directories,
# each with one subfolder per class: Organic, Recyclable, Non-Recyclable.
DATA = Path("dataset")
IMG_SIZE = (224, 224)
BATCH = 32
CLASSES = ["Organic", "Recyclable", "Non-Recyclable"]

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "train", image_size=IMG_SIZE, batch_size=BATCH,
    class_names=CLASSES, label_mode="categorical"
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "validation", image_size=IMG_SIZE, batch_size=BATCH,
    class_names=CLASSES, label_mode="categorical"
)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
])
base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet"
)
base.trainable = False
inputs = tf.keras.Input(shape=(224, 224, 3))
x = augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x * 255.0)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.25)(x)
outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=10)
Path("models").mkdir(exist_ok=True)
model.save("models/waste_classifier.keras")
print("Saved model to models/waste_classifier.keras")
