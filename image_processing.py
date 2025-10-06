import numpy as np
from PIL import Image


def load_image(image_path):

    try:
        # abrir imagem usando pillow
        img = Image.open(image_path).convert("RGB")
        img_array = np.array(img)

        # extrair canais de cor
        R = img_array[:, :, 0]
        G = img_array[:, :, 1]
        B = img_array[:, :, 2]

        return R, G, B, img_array.shape[0], img_array.shape[1]
    except FileNotFoundError:
        print(f"erro: imagem nao encontrada em {image_path}")
        return None, None, None, None, None


def save_image(R, G, B, output_path):

    # empilha os canais de volta para formar uma imagem RGB
    # garante valores no intervalo [0, 255] do tipo uint8
    processed_img_array = np.stack((R, G, B), axis=-1).astype(np.uint8)

    # cria imagem pillow a partir do array numPy
    img = Image.fromarray(processed_img_array, 'RGB')

    img.save(output_path)
    print(f"imagem salva em: {output_path}")


def apply_relu(value):
    return max(0, value)


def apply_identity(value):
    return value


def parse_filter_file(file_path):

    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()

        # le as dimensoes da mascara
        dims = list(map(int, lines[0].strip().split()))
        rows, cols = dims[0], dims[1]

        # le a mascara
        mask_data = []
        for i in range(1, 1 + rows):
            mask_data.append(list(map(float, lines[i].strip().split())))
        mask = np.array(mask_data)

        # le o bias
        bias = int(lines[1 + rows].strip())

        # le a funcao de ativacao
        activation_func_name = lines[2 + rows].strip().lower()
        if activation_func_name == 'relu':
            activation_func = apply_relu
        elif activation_func_name == 'identity':
            activation_func = apply_identity
        else:
            raise ValueError("funcao de ativacao invalida, use 'ReLU' ou 'Identity'.")

        return mask, bias, activation_func

    except FileNotFoundError:
        print(f"erro: arquivo de filtro nao encontrado em {file_path}")
        return None, None, None

'''''
def two_dimensional_correlation(image_channel, mask, bias, activation_func):

    img_height, img_width = image_channel.shape
    mask_height, mask_width = mask.shape

    # calcula o padding necessario p/ que a imagem de saida tenha o mesmo tamanho da entrada
    pad_h = mask_height // 2
    pad_w = mask_width // 2

    # cria imagem de saida com as mesmas dimensoes da imagem original
    output_channel = np.zeros_like(image_channel, dtype=np.float32)

    # aplica padding na imagem para lidar com as bordas
    # np.pad preenche as bordas com zeros por padrao
    padded_image = np.pad(image_channel, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)

    # itera sobre cada pixel da imagem de saida
    for i in range(img_height):
        for j in range(img_width):

            # extrai a regiao da imagem que se sobrepoe a mascara
            # indexação deve ser feita no padded_image
            region = padded_image[i:i + mask_height, j:j + mask_width]

            # realiza o produto interno (escalar) entre a regiao e a mascara
            # adiciona o bias
            # `np.sum(region * mask)` faz o produto elemento a elemento e soma
            correlated_value = np.sum(region * mask) + bias

            # aplica funcao de ativacao
            activated_value = activation_func(correlated_value)

            # armazena o valor no canal de saida.
            # valores serao clipados para o intervalo [0, 255] no final para garantir que sejam validos.
            output_channel[i, j] = activated_value

    return output_channel
'''''


def two_dimensional_correlation(image_channel, mask, bias, activation_func):

    img_height, img_width = image_channel.shape
    mask_height, mask_width = mask.shape

    pad_h = mask_height // 2
    pad_w = mask_width // 2

    output_channel = np.zeros(
        (img_height - 2 * pad_h, img_width - 2 * pad_w), dtype=np.float32)

    for i in range(pad_h, img_height - pad_h):
        for j in range(pad_w, img_width - pad_w):

            region = image_channel[i - pad_h: i + (mask_height - pad_h), j - pad_w: j + (mask_width - pad_w)]

            correlated_value = np.sum(region * mask) + bias

            activated_value = activation_func(correlated_value)

            output_channel[i - pad_h, j - pad_w] = activated_value

    return output_channel


def local_histogram_equalization_expansion(image_channel, window_m, window_n):

    img_height, img_width = image_channel.shape
    output_channel = np.zeros_like(image_channel, dtype=np.float32)

    # calcula o padding necessario para que as janelas se encaixem nas bordas
    pad_m = window_m // 2
    pad_n = window_n // 2

    # adiciona padding a imagem original
    # 'edge' para replicar bordas
    padded_image = np.pad(image_channel, ((pad_m, pad_m), (pad_n, pad_n)), mode='edge')

    # itera sobre cada pixel da imagem
    for i in range(img_height):
        for j in range(img_width):

            # define a regiao da janela
            # coordenadas na imagem padded_image devem levar em conta o padding
            r_start = i
            r_end = i + window_m
            c_start = j
            c_end = j + window_n

            # extrai a janela local da imagem com padding
            window = padded_image[r_start:r_end, c_start:c_end]

            # 1. equalizacao local
            # calcula o histograma da janela
            hist, _ = np.histogram(window.flatten(), bins=256, range=[0, 256])

            # calcula o histograma cumulativo (CDF)
            cdf = hist.cumsum()

            # normaliza o CDF para o intervalo [0, 255]
            # evita divisao por zero para janelas vazias ou constantes
            cdf_min = cdf[cdf > 0].min() if cdf[cdf > 0].size > 0 else 0

            if cdf_min == 0:  # caso a janela seja completamente uniforme, mantem o valor original
                equalized_value = window[pad_m, pad_n]  # pega o valor do pixel central da janela
            else:
                equalized_value = ((cdf[window[pad_m, pad_n]] - cdf_min) /
                                   (window.size - cdf_min)) * 255

            # 2. expansao de histograma local (já implícito na equalização mapeada para [0, 255])
            # equalizacao mapeia o valor do pixel central (window[pad_m, pad_n])
            # de acordo com o CDF da janela local para o intervalo [0, 255].
            # atua como uma forma de expansão de contraste local
            output_channel[i, j] = equalized_value

    return np.clip(output_channel, 0, 255).astype(np.uint8)


def apply_sobel_abs_and_stretch(image_channel):

    # 1. valor absoluto
    abs_channel = np.abs(image_channel).astype(np.float32)

    # 2. normalizacao para [0, 255] baseada no valor maximo teorico do sobel 1020

    # aumentar o valor de normalizacao pode "clarear" mais bordas fracas, mas tambem mais ruido
    # reduzir pode "escurecer" bordas mais fracas
    max_sobel_value = 1020.0

    # para garantir que nao haja divisao por zero se max_sobel_value for 0
    if max_sobel_value == 0:
        normalized_channel = np.zeros_like(abs_channel)
    else:
        # escala os valores do abs_channel em relacao ao max_sobel_value e depois para 0-255
        # multiplica por 255 no final
        normalized_channel = (abs_channel / max_sobel_value) * 255.0

    # garante que os valores estejam no intervalo [0, 255] e converte para uint8
    return np.clip(normalized_channel, 0, 255).astype(np.uint8)
