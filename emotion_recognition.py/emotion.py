import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Emotion mapping for RAVDESS dataset
emotions = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# Emotions used for training
observed_emotions = ['happy', 'sad', 'angry', 'fearful']


def extract_feature(file_name):
    try:
        audio, sample_rate = librosa.load(file_name, sr=None)

        mfccs = np.mean(
            librosa.feature.mfcc(
                y=audio,
                sr=sample_rate,
                n_mfcc=40
            ).T,
            axis=0
        )

        return mfccs

    except Exception as e:
        print("Error:", file_name)
        print(e)
        return None


def load_data():
    x = []
    y = []

    dataset_path = "archive"  # Folder name

    print("Folder exists:", os.path.exists(dataset_path))

    for root, dirs, files in os.walk(dataset_path):
        for file in files:

            if file.endswith(".wav"):

                try:
                    emotion_code = file.split("-")[2]
                    emotion = emotions[emotion_code]

                    if emotion in observed_emotions:

                        file_path = os.path.join(root, file)

                        feature = extract_feature(file_path)

                        if feature is not None:
                            x.append(feature)
                            y.append(emotion)

                except:
                    pass

    return np.array(x), np.array(y)


print("Loading dataset...")

x, y = load_data()

print("Total samples loaded:", len(x))

if len(x) == 0:
    print("\nNo audio files found!")
    print("Make sure the folder structure is:")
    print("archive/Actor_01/*.wav")
    print("archive/Actor_02/*.wav")
    exit()

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.25,
    random_state=42
)

model = MLPClassifier(
    hidden_layer_sizes=(300,),
    learning_rate='adaptive',
    max_iter=500,
    random_state=42
)

print("\nTraining model...")
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("Emotion Recognition Results")
print("==============================")
print("Accuracy: {:.2f}%".format(accuracy * 100))

print("\nSample Predictions:")

for i in range(min(10, len(y_test))):
    print(
        f"Actual: {y_test[i]} | Predicted: {y_pred[i]}"
    )
