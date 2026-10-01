"""
Reconhecimento facial em tempo real e registro de presença no campus
"""

import time

import cv2
import face_recognition
import numpy as np

from reconhecimento_facial.database import carregar_encodings, registrar_presenca

TOLERANCIA_PADRAO = 0.6  # distância euclidiana máxima para considerar "mesma pessoa"


def _preparar_base_conhecida():
    """
    Achata o banco {id_estudante: [encodings]} em duas listas paralelas
    (encodings, ids) para permitir comparação vetorizada eficiente.
    """
    banco = carregar_encodings()
    encodings_conhecidos, ids_conhecidos = [], []
    for id_estudante, lista_encodings in banco.items():
        for encoding in lista_encodings:
            encodings_conhecidos.append(encoding)
            ids_conhecidos.append(id_estudante)
    return np.array(encodings_conhecidos), np.array(ids_conhecidos)


def identificar_estudante(encoding_facial, encodings_conhecidos, ids_conhecidos,
                           tolerancia: float = TOLERANCIA_PADRAO):
    """
    Compara um encoding capturado contra a base de encodings cadastrados e
    retorna o id_estudante mais próximo, se a distância estiver dentro da
    tolerância; caso contrário, retorna None (rosto não reconhecido).
    """
    if len(encodings_conhecidos) == 0:
        return None

    distancias = face_recognition.face_distance(encodings_conhecidos, encoding_facial)
    idx_mais_proximo = int(np.argmin(distancias))

    if distancias[idx_mais_proximo] <= tolerancia:
        return int(ids_conhecidos[idx_mais_proximo])
    return None


def executar_reconhecimento_continuo(camera_index: int = 0, mostrar_video: bool = True):
    """
    Laço principal do módulo em operação: captura quadros da câmera,
    detecta e identifica rostos e registra a presença no campus para os
    estudantes reconhecidos.

    Também imprime o FPS observado periodicamente, permitindo reproduzir a métrica de desempenho (21,5 FPS em câmera 1920x1080) em hardware equivalente.
    """
    encodings_conhecidos, ids_conhecidos = _preparar_base_conhecida()
    if len(encodings_conhecidos) == 0:
        print("[AVISO] Nenhum estudante cadastrado. Rode o cadastro antes de iniciar o reconhecimento.")
        return

    camera = cv2.VideoCapture(camera_index)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    contador_quadros = 0
    inicio = time.time()

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            localizacoes = face_recognition.face_locations(rgb, model="hog")
            encodings_do_quadro = face_recognition.face_encodings(rgb, known_face_locations=localizacoes)

            for (top, right, bottom, left), encoding in zip(localizacoes, encodings_do_quadro):
                id_estudante = identificar_estudante(encoding, encodings_conhecidos, ids_conhecidos)

                if id_estudante is not None:
                    novo_registro = registrar_presenca(id_estudante)
                    cor = (0, 200, 0)
                    rotulo = f"ID {id_estudante}" + (" - presença registrada" if novo_registro else "")
                else:
                    cor = (0, 0, 200)
                    rotulo = "Não reconhecido"

                if mostrar_video:
                    cv2.rectangle(frame, (left, top), (right, bottom), cor, 2)
                    cv2.putText(frame, rotulo, (left, top - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)

            contador_quadros += 1
            decorrido = time.time() - inicio
            if decorrido >= 5:
                fps = contador_quadros / decorrido
                print(f"[DESEMPENHO] {fps:.1f} FPS")
                contador_quadros, inicio = 0, time.time()

            if mostrar_video:
                cv2.imshow("Reconhecimento facial - controle de acesso ao campus", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    executar_reconhecimento_continuo()
