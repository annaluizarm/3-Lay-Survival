#IMPORTANDO BIBLIOTECAS
import cv2 # PARA ANÁLISE DAS IMAGENS
import numpy as np # PARA MANIPULAÇÃO DE MATRIZES E VETORES (PACOTE NUMÉRICO)
import matplotlib.pyplot as plt # PARA PLOTAR GRÁFICOS
import os #PARA BUSCAR O NOME DOS ARQUIVOS

nome_arquivo = 'image2.png'

def conta_todas(nome_arquivo, mostrar_passos):

   
    # 1. Carregar imagem
   
    img_gray = cv2.imread(nome_arquivo, cv2.IMREAD_GRAYSCALE)

    # 1.1 Remover rodapé (retirado 10% da altura, aproximando para um valor inteiro)
    h, w = img_gray.shape
    img_gray = img_gray[:int(h * 0.90), :]

    # 1.2 Imagem colorida para desenhar os circulos vermelhos em todas as esferas
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    if mostrar_passos:
        plt.title('1 - Imagem Original')
        plt.imshow(img_gray, cmap='gray')
        plt.show()

   
    # 2. Realce de contraste (Método CLAHE)
   
    clahe = cv2.createCLAHE(
        clipLimit=4.0,
        tileGridSize=(5, 5)  #observa área de 5x5 pixels
    )

    img_contr_realçado = clahe.apply(img_gray)

    if mostrar_passos:
        plt.title('2 - CLAHE')
        plt.imshow(img_contr_realçado, cmap='gray')
        plt.show()

   
    # 3. Suavização (imagem "embaçada" para diminuir ruído) - "passa baixas"
   
    img_blur = cv2.GaussianBlur(img_contr_realçado, (5, 5), 0)

    if mostrar_passos:
        plt.title('3 - Blur')
        plt.imshow(img_blur, cmap='gray')
        plt.show()

   
    # 4. Detectar esferas escuras
   
    th_dark = cv2.adaptiveThreshold(
        img_blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        51,
        5
    )

    if mostrar_passos:
        plt.title('4 - Threshold Esferas Escuras')
        plt.imshow(th_dark, cmap='gray')
        plt.show()

   
    # 5. Detectar bordas das esferas claras
   
    lap = cv2.Laplacian(img_blur, cv2.CV_64F)

    lap = np.uint8(np.absolute(lap))

    if mostrar_passos:
        plt.title('5 - Laplaciano')
        plt.imshow(lap, cmap='gray')
        plt.show()

    _, th_light = cv2.threshold(
        lap,
        35,     # ajuste fino aqui
        255,
        cv2.THRESH_BINARY
    )

    if mostrar_passos:
        plt.title('6 - Bordas Esferas Claras')
        plt.imshow(th_light, cmap='gray')
        plt.show()

   
    # 6. Combinar máscaras
   
    combined = cv2.bitwise_or(th_dark, th_light)

    if mostrar_passos:
        plt.title('7 - Máscara Combinada')
        plt.imshow(combined, cmap='gray')
        plt.show()

   
    # 7. Limpeza morfológica (mantém apenas padrões circulares)
   
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    clean = cv2.morphologyEx(
        combined,
        cv2.MORPH_OPEN,
        kernel
    )

    if mostrar_passos:
        plt.title('8 - Limpeza Morfológica')
        plt.imshow(clean, cmap='gray')
        plt.show()

   
    # 8. Encontrar contornos
   
    contours, _ = cv2.findContours(
        clean,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

   
    # 9. Contagem
   
    areas_px = []
    num_total_esferas = 0

    for cnt in contours:

        area = cv2.contourArea(cnt)

        # remover ruído pequeno
        if area < 20:
            continue

        num_total_esferas += 1
        areas_px.append(area)

        cv2.drawContours(
            img_color,
            [cnt],
            -1,
            (0, 0, 255),
            1
        )

    areas_px = np.array(areas_px)

    print(f"Número total de esferas: {num_total_esferas}")

   
    # 10. Calibração espacial
   
    comprimento_barra_px = 345

    micrometros_por_pixel = 400.0 / comprimento_barra_px
    fator_area = micrometros_por_pixel ** 2


   
    # 11. Mostrar resultado
   
    fig, axs = plt.subplots(1, 2, figsize=(15, 7))

    axs[0].imshow(img_gray, cmap='gray')
    axs[0].axis('off')
    axs[0].set_title("Original")

    img_color_rgb = cv2.cvtColor(
        img_color,
        cv2.COLOR_BGR2RGB
    )

    axs[1].imshow(img_color_rgb)
    axs[1].axis('off')
    axs[1].set_title("Detectadas")

    plt.show()

   
    # 12. Salvar resultado
   
    cv2.imwrite(
        "Resultados/RESULTADO_" + nome_arquivo + "todas.png",
        img_color
    )

    return num_total_esferas

def conta_vivas (nome_arquivo, mostrar_passos):

    # Carregar imagem - Leitura em escala de cinza, ou seja, de preto (0) a branco (255)
    # Para analisar a imagem em python, é preciso transformar a imagem em uma matriz

    img_gray = cv2.imread(nome_arquivo, cv2.IMREAD_GRAYSCALE)
 
    #print('\n tamanho da imagem (n linhas, n colunas):', img_gray.shape)

    # Remover rodapé
    # ATENÇÃO: só faça isso se a barra de escala
    # NÃO estiver sendo usada depois
   
    h, w = img_gray.shape
    img_gray = img_gray[:int(h * 0.90), :]

    # Imagem colorida para desenhar
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    if mostrar_passos:
        plt.title('Imagem Original')
        plt.imshow(img_gray, cmap='gray')
        plt.show()
            
   
    # 3. Realce de contraste
   
    img_eq = cv2.equalizeHist(img_gray)
    
    if mostrar_passos:
        plt.title('3 - Realce de Contraste')
        plt.imshow(img_eq, cmap='gray')
        plt.show()

   
    # 4. Limiarização adaptativa
   
    th = cv2.adaptiveThreshold(
        img_eq,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        51,
        5
    )

    if mostrar_passos:
        plt.title('4 - Limiarização Adaptativa')
        plt.imshow(th, cmap='gray')
        plt.show()

   
    # 5. Limpeza morfológica
   
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
    clean = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)

    if mostrar_passos:
        plt.title('5 - Limpeza Morfológica')
        plt.imshow(clean, cmap='gray')
        plt.show()

   
    # 6. Encontrar contornos
   
    contours, _ = cv2.findContours(
        clean,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
        
   
    # 7. Contagem + áreas (em px²)
   
    areas_px = []
    num_vivas = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)

        num_vivas += 1
        areas_px.append(area)

        # desenhar contorno em vermelho
        cv2.drawContours(
            img_color,
            [cnt],
            -1,
            (0, 0, 255),  # vermelho (BGR)
            1
        )

    areas_px = np.array(areas_px)

    print(f"Número de esferas vivas: {num_vivas}")


   
    # 8. Calibração espacial
   
    # comprimento da barra de 400 µm medido EM PIXELS
    comprimento_barra_px = 345  # <-- AJUSTE PARA SUA MEDIÇÃO REAL

    micrometros_por_pixel = 400.0 / comprimento_barra_px
    fator_area = micrometros_por_pixel ** 2

    print("Área total (px^2): ", img_gray.shape[0]*img_gray.shape[1])
    print("Área esferas (px^2): ", np.sum(areas_px))
    print("Porosidade (%)", round(100*(np.sum(areas_px)/(img_gray.shape[0]*img_gray.shape[1])),2),"%")

    fig, axs = plt.subplots(1,2, figsize=(15,7))
    axs[0].imshow(img_gray,cmap='gray')
    axs[0].axis('off')

    img_color_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
    axs[1].imshow(img_color_rgb)
    axs[1].axis('off')

    plt.show()

   
    # 10. Salvar imagem final
   
    cv2.imwrite("Resultados/RESULTADO_"+ nome_arquivo +".png", img_color)

    return num_vivas


# =========================
# Executar
# =========================
num_total_esferas = conta_todas(nome_arquivo, mostrar_passos=True)

num_vivas = conta_vivas(nome_arquivo, mostrar_passos=True)

sobrevivencia = num_vivas/num_total_esferas
print("Sobrevivência: ", 100*sobrevivencia, "%")