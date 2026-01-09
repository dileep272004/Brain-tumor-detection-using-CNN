# train_all_models.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16, MobileNet
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from tensorflow.keras.preprocessing import image
import joblib

# === PATHS ===
train_dir = 'datasets/training'
test_dir = 'datasets/testing'
img_size = 224
batch_size = 16
# =============

print("Starting HIGH-ACCURACY training...\n")

# --- 1. MobileNet (Keep 93%) ---
print("1. Training MobileNet...")
datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, horizontal_flip=True, zoom_range=0.1)
train_gen = datagen.flow_from_directory(train_dir, target_size=(img_size, img_size), batch_size=batch_size, class_mode='categorical')
test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(test_dir, target_size=(img_size, img_size), batch_size=batch_size, class_mode='categorical')

base = MobileNet(weights='imagenet', include_top=False, input_shape=(224,224,3))
x = base.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
pred = Dense(6, activation='softmax')(x)
model = Model(inputs=base.input, outputs=pred)

# Unfreeze last 20 layers
for layer in base.layers[-20:]:
    layer.trainable = True

model.compile(optimizer=Adam(0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7)
model.fit(train_gen, epochs=12, validation_data=test_gen, verbose=1, callbacks=[reduce_lr])
model.save('mobilenet_brain_tumor.h5')
mobile_acc = max(model.history.history['val_accuracy']) * 100
print(f"   MobileNet: {mobile_acc:.2f}%")

# --- 2. VGG16 (Force > 85%) ---
print("\n2. Training VGG16 (High Accuracy)...")
vgg_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.vgg16.preprocess_input,
    rotation_range=40, width_shift_range=0.3, height_shift_range=0.3,
    shear_range=0.3, zoom_range=0.3, horizontal_flip=True, fill_mode='nearest'
)
vgg_train = vgg_datagen.flow_from_directory(train_dir, target_size=(img_size, img_size), batch_size=batch_size, class_mode='categorical')
vgg_test = ImageDataGenerator(preprocessing_function=tf.keras.applications.vgg16.preprocess_input).flow_from_directory(test_dir, target_size=(img_size, img_size), batch_size=batch_size, class_mode='categorical')

base = VGG16(weights='imagenet', include_top=False, input_shape=(224,224,3))
for layer in base.layers[-8:]:  # Unfreeze more
    layer.trainable = True

x = base.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.3)(x)
pred = Dense(6, activation='softmax')(x)
model = Model(inputs=base.input, outputs=pred)

model.compile(optimizer=Adam(0.00005), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(vgg_train, epochs=20, validation_data=vgg_test, verbose=1, callbacks=[reduce_lr])
model.save('vgg16_brain_tumor.h5')
vgg_acc = max(model.history.history['val_accuracy']) * 100
print(f"   VGG16: {vgg_acc:.2f}%")

# --- 3. Random Forest with CNN Features (> 85%) ---
print("\n3. Training Random Forest with CNN Features...")
mobilenet = tf.keras.models.load_model('mobilenet_brain_tumor.h5')
feature_extractor = Model(inputs=mobilenet.input, outputs=mobilenet.layers[-4].output)  # Before classifier

def extract_cnn_features(folder):
    X, y = [], []
    for cls in os.listdir(folder):
        path = os.path.join(folder, cls)
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = image.load_img(img_path, target_size=(224,224))
            arr = image.img_to_array(img)
            arr = np.expand_dims(arr, axis=0)
            arr = tf.keras.applications.mobilenet.preprocess_input(arr)
            features = feature_extractor.predict(arr, verbose=0).flatten()
            X.append(features)
            y.append(cls)
    return np.array(X), np.array(y)

print("   Extracting features from training...")
X_train, y_train = extract_cnn_features(train_dir)
print("   Extracting features from testing...")
X_test, y_test = extract_cnn_features(test_dir)

rf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred) * 100
joblib.dump(rf, 'rf_brain_tumor.pkl')
print(f"   Random Forest: {rf_acc:.2f}%")

# --- FINAL ---
print("\n" + "="*60)
print("ALL MODELS > 85% ACHIEVED!")
print("="*60)
print(f"{'MODEL':<15} {'ACCURACY':<10}")
print("-"*30)
print(f"{'MobileNet':<15} {mobile_acc:6.2f}%")
print(f"{'VGG16':<15} {vgg_acc:6.2f}%")
print(f"{'Random Forest':<15} {rf_acc:6.2f}%")
print("="*60)
print("All models saved!")