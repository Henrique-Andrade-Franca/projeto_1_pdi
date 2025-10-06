import image_processing as ip
import os


def main():

    input_image_path = "Shapes.png"

    # carrega a imagem
    R, G, B, height, width = ip.load_image(input_image_path)

    if R is None:
        print("nao foi possivel carregar a imagem.")
        return

    print(f"\nimagem '{input_image_path}' carregada. dimensoes: {width}x{height} pixels.")

    while True:
        print("\nescolha uma opcao:")
        print("1. aplicar correlacao bidimensional (filtro)")
        print("2. aplicar equalizacao e expansao de histograma local")
        print("3. salvar imagem atual")
        print("4. carregar outra imagem")
        print("5. sair")

        choice = input("digite o numero da opcao: ")

        if choice == '1':
            filter_file = input("digite o nome do arquivo (.txt), ex: 'mascara.txt' 'mascara_sobel.txt': ")
            if not os.path.exists(filter_file):
                print(f"erro: arquivo de filtro '{filter_file}' nao encontrado.")
                continue

            mask, bias, activation_func = ip.parse_filter_file(filter_file)

            if mask is None:
                print("nao foi possivel carregar o filtro.")
                continue

            print(f"\naplicando filtro '{filter_file}'...")

            # aplica o filtro em cada canal separadamente
            # para filtros sobel, precisa de um tratamento apos a correlacao
            is_sobel_filter = "sobel" in filter_file.lower()

            R_filtered = ip.two_dimensional_correlation(R, mask, bias, activation_func)
            G_filtered = ip.two_dimensional_correlation(G, mask, bias, activation_func)
            B_filtered = ip.two_dimensional_correlation(B, mask, bias, activation_func)

            if is_sobel_filter:
                print("aplicando valor absoluto e expansao de histograma para visualizacao sobel...")
                R = ip.apply_sobel_abs_and_stretch(R_filtered)
                G = ip.apply_sobel_abs_and_stretch(G_filtered)
                B = ip.apply_sobel_abs_and_stretch(B_filtered)
            else:
                R = R_filtered
                G = G_filtered
                B = B_filtered

            print("correlacao aplicada!")

        elif choice == '2':
            try:
                window_m = int(input("digite a altura da janela (m): "))
                window_n = int(input("digite a largura da janela (n): "))
                if window_m <= 0 or window_n <= 0:
                    print("as dimensoes da janela devem ser maiores que zero.")
                    continue
            except ValueError:
                print("entrada invalida. digite numeros inteiros para as dimensoes.")
                continue

            print(f"\naplicando equalizacao e expansao de histograma local com janela {window_m}x{window_n}...")
            R = ip.local_histogram_equalization_expansion(R, window_m, window_n)
            G = ip.local_histogram_equalization_expansion(G, window_m, window_n)
            B = ip.local_histogram_equalization_expansion(B, window_m, window_n)
            print("equalizacao e expansao de histograma local aplicadas!")

        elif choice == '3':
            output_image_path = input("digite o nome do arquivo para salvar (ex: 'output_image.png'): ")
            ip.save_image(R, G, B, output_image_path)

        elif choice == '4':

            # lista de imagens disponiveis
            available_images = [
                "Shapes.png",
                "testpat.1k.color2.tif",
                "CobblestoneBrickCityAlley_byBrunoPassigatti.jpg"
            ]

            print("escolha uma das opçoes ou digite o caminho para uma nova:")
            for i, img_name in enumerate(available_images, 1):
                print(f"  {i}. {img_name}")

            new_image_choice = input("digite o numero da imagem ou o caminho do arquivo: ")

            try:
                # tenta converter a escolha para um numero
                choice_index = int(new_image_choice) - 1

                # verifica se o indice esta dentro do range das opçoes
                if 0 <= choice_index < len(available_images):
                    new_image_path = available_images[choice_index]
                else:
                    print("opcao invalida. nenhuma imagem foi carregada.")
                    continue

            except ValueError:
                # se a entrada nao for um numero, assume-se que e um caminho de arquivo
                new_image_path = new_image_choice

            R, G, B, height, width = ip.load_image(new_image_path)
            if R is None:
                print("nao foi possivel carregar a nova imagem. mantendo a anterior.")
            else:
                # atualiza a variavel input_image_path para a nova imagem carregada
                input_image_path = new_image_path
                print(f"nova imagem '{input_image_path}' carregada. dimensoes: {width}x{height} pixels.")

        elif choice == '5':
            print("saindo do programa.")
            break
        else:
            print("opcao invalida. digite um numero de 1 a 5.")


if __name__ == "__main__":
    main()
