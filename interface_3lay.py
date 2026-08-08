import streamlit as st

#IMPORTANDO BIBLIOTECAS
import cv2 # PARA ANÁLISE DAS IMAGENS
import numpy as np # PARA MANIPULAÇÃO DE MATRIZES E VETORES (PACOTE NUMÉRICO)
import matplotlib.pyplot as plt # PARA PLOTAR GRÁFICOS
import os #PARA BUSCAR O NOME DOS ARQUIVOS

nome_arquivo = 'image2.png'

def conta_todas(img, mostrar_passos):

    print('mostrar passos? ', mostrar_passos)

    # 1. Carregar imagem

    file_bytes = np.asarray(bytearray(img.read()), dtype=np.uint8)
    img_gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    # 1.1 Imagem colorida para desenhar os circulos vermelhos em todas as esferas
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('1 - Imagem Original')
        plt.imshow(img_gray, cmap='gray')
        with col2:
            fig
        
    # 2. Realce de contraste (Método CLAHE)
   
    clahe = cv2.createCLAHE(
        clipLimit=4.0,
        tileGridSize=(5, 5)  #observa área de 5x5 pixels
    )

    img_contr_realçado = clahe.apply(img_gray)

    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('2 - CLAHE')
        plt.imshow(img_contr_realçado, cmap='gray')
        with col2:
            fig

   
    # 3. Suavização (imagem "embaçada" para diminuir ruído) - "passa baixas"
   
    img_blur = cv2.GaussianBlur(img_contr_realçado, (5, 5), 0)

    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('3 - Blur')
        plt.imshow(img_blur, cmap='gray')
        with col2:
            fig

   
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
        fig = plt.figure(figsize=(15, 7))
        plt.title('4 - Threshold Esferas Escuras')
        plt.imshow(th_dark, cmap='gray')
        plt.show()
        with col2:
            fig

   
    # 5. Detectar bordas das esferas claras
   
    lap = cv2.Laplacian(img_blur, cv2.CV_64F)

    lap = np.uint8(np.absolute(lap))

    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('5 - Laplaciano')
        plt.imshow(lap, cmap='gray')
        with col2:
            fig

    _, th_light = cv2.threshold(
        lap,
        35,     # ajuste fino aqui
        255,
        cv2.THRESH_BINARY
    )

    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('6 - Bordas Esferas Claras')
        plt.imshow(th_light, cmap='gray')
        with col2:
            fig

   
    # 6. Combinar máscaras
   
    combined = cv2.bitwise_or(th_dark, th_light)

    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('7 - Máscara Combinada')
        plt.imshow(combined, cmap='gray')
        with col2:
            fig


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
        fig = plt.figure(figsize=(15, 7))
        plt.title('8 - Limpeza Morfológica')
        plt.imshow(clean, cmap='gray')
        with col2:
            fig


   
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
   
    fig = plt.figure(figsize=(15, 7))

    img_color_rgb = cv2.cvtColor(
        img_color,
        cv2.COLOR_BGR2RGB
    )

    plt.imshow(img_color_rgb)
    plt.axis('off')
    plt.title("Esferas Totais")

    with col2:
        fig

   
    # 12. Salvar resultado
   
    #cv2.imwrite(
       # "Resultados/RESULTADO_" + img + "todas.png",
      #  img_color
    #)

    return num_total_esferas

def conta_vivas (img, mostrar_passos):

    # Carregar imagem - Leitura em escala de cinza, ou seja, de preto (0) a branco (255)
    # Para analisar a imagem em python, é preciso transformar a imagem em uma matriz

    file_bytes = np.asarray(bytearray(img.read()), dtype=np.uint8)
    img_gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
 

    # Imagem colorida para desenhar
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('Imagem Original')
        plt.imshow(img_gray, cmap='gray')
        with col3:
            fig
            
    # 3. Realce de contraste
   
    img_eq = cv2.equalizeHist(img_gray)
    
    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('3 - Realce de Contraste')
        plt.imshow(img_eq, cmap='gray')
        with col3:
            fig

   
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
        fig = plt.figure(figsize=(15, 7))
        plt.title('4 - Limiarização Adaptativa')
        plt.imshow(th, cmap='gray')
        with col3:
            fig

   
    # 5. Limpeza morfológica
   
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
    clean = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)

    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('5 - Limpeza Morfológica')
        plt.imshow(clean, cmap='gray')
        with col3:
            fig

   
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
    porosidade = round(100*(np.sum(areas_px)/(img_gray.shape[0]*img_gray.shape[1])),2)
    print("Porosidade", porosidade,"%")

    fig = plt.figure(figsize=(15, 7))
    
    img_color_rgb = cv2.cvtColor(
        img_color,
        cv2.COLOR_BGR2RGB
    )

    plt.imshow(img_color_rgb)
    plt.axis('off')
    plt.title("Esferas Vivas")

    with col3:
        fig

   
    # 10. Salvar imagem final
   
    #cv2.imwrite("Resultados/RESULTADO_"+ img +".png", img_color)

    return num_vivas, porosidade


# INTERFACE 
st.set_page_config(layout="wide")
st.title("CALCULADORA DE SOBREVIVÊNCIA E POROSIDADE DE MICROESFERAS")
st.text("This is text\n[and more text](that's not a Markdown link).")

col1, col2, col3 = st.columns([2,1,1])
with col1: 
    uploaded_files = st.file_uploader("Upload data", accept_multiple_files=True, type=["png", "jpeg", "jpg", "tif"])

    chk_mostrar_passos = st.toggle('Mostrar Passos')

    if st.button("Analisar"):
        resultados = {
            "Arquivo":[],
            "Nº Total de Esferas": [], 
            "Nº de Esferas Vivas": [], 
            "Porosidade (%)": [],
            "Sobrevivência (%)": []
        }

        for img in uploaded_files: 

            # Realiza análises
            num_total_esferas = conta_todas(img, mostrar_passos=chk_mostrar_passos)
            img.seek(0)
            num_vivas, porosidade = conta_vivas(img, mostrar_passos=chk_mostrar_passos)
            
            sobrevivencia = num_vivas/num_total_esferas
            print("Sobrevivência: ", 100*sobrevivencia, "%")

            resultados["Arquivo"].append(img.name)
            resultados["Nº Total de Esferas"].append(num_total_esferas)
            resultados["Nº de Esferas Vivas"].append(num_vivas)
            resultados["Porosidade (%)"].append(porosidade)
            resultados["Sobrevivência (%)"].append(100*sobrevivencia)

        # Mostra tabela com resultados
        st.table(resultados, border="horizontal")


with st.bottom:
    st.caption("© 2026 - LAMP - ICT UNIFESP SJC - Anna Luiza Mirhan")
