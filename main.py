
import cv2
import mediapipe as mp
from pathlib import Path


# Caminhos dos arquivos
pasta_projeto = Path(__file__).parent
pasta_assets = pasta_projeto / "assets"

# Carregar os filtros
jumento = cv2.imread(
    str(pasta_assets / "jumento.png"),
    cv2.IMREAD_UNCHANGED
)

brasil = cv2.imread(
    str(pasta_assets / "brasil.png"),
    cv2.IMREAD_UNCHANGED
)

if jumento is None or brasil is None:
    raise FileNotFoundError(
        "Verifique as imagens na pasta assets."
    )


# Função para identificar os gestos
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


# Função para aplicar os filtros no rosto
def aplicar_filtro(imagem, filtro, x, y, largura, altura):
    altura_imagem, largura_imagem = imagem.shape[:2]

    x = max(0, x)
    y = max(0, y)

    largura = min(largura, largura_imagem - x)
    altura = min(altura, altura_imagem - y)

    if largura <= 0 or altura <= 0:
        return

    filtro = cv2.resize(filtro, (largura, altura))

    area_rosto = imagem[y:y + altura, x:x + largura]

    if filtro.ndim == 3 and filtro.shape[2] == 4:
        transparencia = filtro[:, :, 3] / 255.0

        for canal in range(3):
            area_rosto[:, :, canal] = (
                transparencia * filtro[:, :, canal]
                + (1 - transparencia) * area_rosto[:, :, canal]
            )

    else:
        if filtro.ndim == 2:
            filtro = cv2.cvtColor(
                filtro, cv2.COLOR_GRAY2BGR
            )

        area_rosto[:] = filtro


# Configuração da detecção facial
detector_rosto = cv2.CascadeClassifier(
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)


# Configuração do MediaPipe
modelo = pasta_projeto / "hand_landmarker.task"

opcoes = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(modelo)
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4
)

detector_maos = (
    mp.tasks.vision.HandLandmarker.create_from_options(
        opcoes
    )
)


# Abrir a câmera
camera = cv2.VideoCapture(0)

try:
    while True:
        sucesso, imagem = camera.read()

        if not sucesso:
            break

        imagem = cv2.flip(imagem, 1)

        # Detectar rostos
        cinza = cv2.cvtColor(
            imagem, cv2.COLOR_BGR2GRAY
        )

        rostos = detector_rosto.detectMultiScale(
            cinza,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(150, 150)
        )

        # Detectar mãos
        rgb = cv2.cvtColor(
            imagem, cv2.COLOR_BGR2RGB
        )

        imagem_mp = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        resultado = detector_maos.detect(imagem_mp)

        altura, largura = imagem.shape[:2]

        gestos = []

        # Identificar gestos e desenhar pontos
        for mao in resultado.hand_landmarks:

            gestos.append(identificar_gesto(mao))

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

        # Escolher o filtro
        filtro_atual = None

        if gestos.count("2") == 2:
            texto = "22 detectado!"
            filtro_atual = brasil

        elif "L" in gestos:
            texto = "L detectado!"
            filtro_atual = jumento

        elif "2" in gestos:
            texto = "2 detectado!"

        else:
            texto = "Nenhum gesto"

        # Aplicar filtro no maior rosto detectado
        if len(rostos) > 0:

            x, y, largura_rosto, altura_rosto = max(
                rostos,
                key=lambda rosto: rosto[2] * rosto[3]
            )

            if filtro_atual is not None:
                aplicar_filtro(
                    imagem,
                    filtro_atual,
                    x,
                    y,
                    largura_rosto,
                    altura_rosto
                )

            else:
                cv2.rectangle(
                    imagem,
                    (x, y),
                    (x + largura_rosto, y + altura_rosto),
                    (0, 255, 0),
                    2
                )

        # Mostrar gesto identificado
        cv2.putText(
            imagem,
            texto,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Mostrar quantidade de mãos
        quantidade = len(resultado.hand_landmarks)

        cv2.putText(
            imagem,
            f"Maos detectadas: {quantidade}",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Mostrar a câmera
        cv2.imshow("FaceTest", imagem)

        # Pressionar Q para sair
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    detector_maos.close()
    camera.release()
    cv2.destroyAllWindows()
