import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles
import numpy as np
import matplotlib.pyplot as plt
import cv2

# ---------- функции визуализации ----------

def draw_landmarks_on_image(rgb_image, detection_result):
    face_landmarks_list = detection_result.face_landmarks
    annotated_image = np.copy(rgb_image)

    for idx in range(len(face_landmarks_list)):
        face_landmarks = face_landmarks_list[idx]

        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style()
        )

        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_contours_style()
        )

        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style()
        )

        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style()
        )

    return annotated_image


def plot_face_blendshapes_bar_graph(face_blendshapes):
    names = [c.category_name for c in face_blendshapes]
    scores = [c.score for c in face_blendshapes]

    ranks = range(len(names))
    fig, ax = plt.subplots(figsize=(12, 12))
    bar = ax.barh(ranks, scores)
    ax.set_yticks(ranks, names)
    ax.invert_yaxis()

    for score, patch in zip(scores, bar.patches):
        plt.text(patch.get_x() + patch.get_width(), patch.get_y(), f"{score:.4f}")

    ax.set_xlabel('Score')
    ax.set_title("Face Blendshapes")
    plt.tight_layout()
    plt.show()


# ---------- создание FaceLandmarker ----------

base_options = python.BaseOptions(
    model_asset_path='face_landmarker_v2_with_blendshapes.task'
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=1
)

detector = vision.FaceLandmarker.create_from_options(options)

# ---------- загрузка изображения ----------



image = mp.Image.create_from_file("image.png")

# ---------- распознавание ----------

detection_result = detector.detect(image)

# ---------- визуализация ----------

annotated_image = draw_landmarks_on_image(image.numpy_view(), detection_result)

cv2.imshow("Result", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
cv2.waitKey(0)



cv2.destroyAllWindows()

# ---------- график blendshapes ----------

plot_face_blendshapes_bar_graph(detection_result.face_blendshapes[0])

# ---------- матрица трансформации ----------

print("Transformation matrix:")
print(detection_result.facial_transformation_matrixes)