"""
Cadastro de estudantes no módulo de reconhecimento facial
"""

import os
import time

import cv2
import face_recognition

from reconhecimento_facial.database import salvar_encoding

N_IMAGENS_PADRAO = 5  # 5 imagens por pessoa nos testes


def extrair_encoding_de_imagem(caminho_imagem: str):
    """
    Carrega uma imagem do disco e extrai o encoding facial (128-d) usando o
    modelo CNN da face_recognition. Retorna None se nenhum rosto for
    detectado na imagem.
    """
    imagem = face_recognition.load_image_file(caminho_imagem)
    localizacoes = face_recognition.face_locations(imagem, model="cnn")
    if not localizacoes:
        return None
    encodings = face_recognition.face_encodings(imagem, known_face_locations=localizacoes)
    return encodings[0] if encodings else None


def cadastrar_a_partir_de_diretorio(id_estudante: int, diretorio_imagens: str) -> int:
    """
    Cadastra um estudante a partir de um diretório contendo fotos do rosto
    dele (uso típico em cadastro em lote / migração de fotos já existentes).
    Retorna quantos encodings foram extraídos e salvos com sucesso.
    """
    extensoes = (".jpg", ".jpeg", ".png")
    n_salvos = 0
    for nome_arquivo in sorted(os.listdir(diretorio_imagens)):
        if not nome_arquivo.lower().endswith(extensoes):
            continue
        caminho = os.path.join(diretorio_imagens, nome_arquivo)
        encoding = extrair_encoding_de_imagem(caminho)
        if encoding is not None:
            salvar_encoding(id_estudante, encoding)
            n_salvos += 1
    return n_salvos


def cadastrar_via_webcam(id_estudante: int, n_imagens: int = N_IMAGENS_PADRAO,
                          camera_index: int = 0) -> int:
    """
    Cadastra um estudante capturando `n_imagens` fotos do rosto diretamente
    da câmera ( câmera de
    1920x1080, captura de 5 imagens por pessoa).

    O usuário deve posicionar o rosto na câmera; a captura ocorre em
    intervalos curtos para obter pequenas variações de ângulo/expressão,
    o que melhora a robustez do reconhecimento posterior.
    """
    camera = cv2.VideoCapture(camera_index)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    n_salvos = 0
    try:
        while n_salvos < n_imagens:
            ok, frame = camera.read()
            if not ok:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            localizacoes = face_recognition.face_locations(rgb, model="hog")

            if localizacoes:
                encodings = face_recognition.face_encodings(rgb, known_face_locations=localizacoes)
                if encodings:
                    salvar_encoding(id_estudante, encodings[0])
                    n_salvos += 1
                    print(f"[CADASTRO] Imagem {n_salvos}/{n_imagens} capturada "
                          f"para o estudante {id_estudante}.")
                    time.sleep(0.8)  # pequena pausa entre capturas

            cv2.imshow("Cadastro facial - pressione 'q' para cancelar", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return n_salvos
