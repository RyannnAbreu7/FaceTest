
import cv2
import mediapipe as mp
from pathlib import Path

def identificar_gesto(mao):
    indicador = mao[8].y < mao[6].y
    medio = mao[12].y < mao[10].y
    anelar = mao[16].y < mao[14].y
    mindinho = mao[20].y < mao[18].y

    polegar = abs(mao[4].x - mao[5].x) > abs(
        mao[3].x - mao[5].x
    )

    if indicador and polegar and not medio and not anelar and not mindinho:
        return "L"

    elif indicador and medio and not anelar and not mindinho:
        return "2"

    else:
        return "Nenhum"


# Configuração da detecção facial
detector_rosto = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Configuração da detecção das mãos
modelo = Path(__file__).parent / "hand_landmarker.task"

opcoes = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(modelo)
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2
)

detector_maos = mp.tasks.vision.HandLandmarker.create_from_options(
    opcoes
)

camera = cv2.VideoCapture(0)

while True:
    sucesso, imagem = camera.read()

    if not sucesso:
        break

    imagem = cv2.flip(imagem, 1)

    # Detectar o rosto
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    rostos = detector_rosto.detectMultiScale(
        cinza,
        scaleFactor=1.1,
        minNeighbors=8,
        minSize=(150, 150)
    )

    for x, y, largura, altura in rostos:
        cv2.rectangle(
            imagem,
            (x, y),
            (x + largura, y + altura),
            (0, 255, 0),
            2
        )

    # Detectar as mãos
    rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)

    imagem_mp = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    resultado = detector_maos.detect(imagem_mp)

    gestos = []

    for mao in resultado.hand_landmarks:
        gestos.append(identificar_gesto(mao))

    if gestos.count("2") == 2:
        texto = "22 detectado!"

    elif "L" in gestos:
        texto = "L detectado!"

    else:
        texto = "Nenhum gesto"

    cv2.putText(
        imagem,
        texto,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )


    altura, largura = imagem.shape[:2]

    for mao in resultado.hand_landmarks:
        for ponto in mao:
            x = int(ponto.x * largura)
            y = int(ponto.y * altura)

            cv2.circle(
                imagem,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )

    cv2.imshow("FaceTest", imagem)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector_maos.close()
camera.release()
cv2.destroyAllWindows()
