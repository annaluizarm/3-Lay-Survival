import streamlit as st

#IMPORTANDO BIBLIOTECAS
import cv2 # PARA ANÁLISE DAS IMAGENS
import numpy as np # PARA MANIPULAÇÃO DE MATRIZES E VETORES (PACOTE NUMÉRICO)
import matplotlib.pyplot as plt # PARA PLOTAR GRÁFICOS
import os #PARA BUSCAR O NOME DOS ARQUIVOS

def conta_todas(img, limiar_classifica, limiar_detecta, mostrar_passos):

    print('mostrar passos? ', mostrar_passos)

    # 1. Carregar imagem

    file_bytes = np.asarray(bytearray(img.read()), dtype=np.uint8)
    img_gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    if remover_rodape:
        # Remover rodapé (retirado 10% da altura, aproximando para um valor inteiro)
        h, w = img_gray.shape
        img_gray = img_gray[:int(h * 0.90), :]

    # 1.1 Imagem colorida para desenhar os circulos vermelhos em todas as esferas
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('1 - Imagem Original')
        plt.imshow(img_gray, cmap='gray')
        with col2:
            fig
        
    # 2. Realce de contraste (Método CLAHE)
   
    # clahe = cv2.createCLAHE(
    #     clipLimit=4.0,
    #     tileGridSize=(5, 5)  #observa área de 5x5 pixels
    # )

    # img_contr_realçado = clahe.apply(img_contr_realçado)

    # 2. Realce de contraste
    img_contr_realçado = cv2.equalizeHist(img_gray)


    if mostrar_passos:
        fig = plt.figure(figsize=(15, 7))
        plt.title('2 - Realce de Contraste (Equaliza Histograma)')
        plt.imshow(img_contr_realçado, cmap='gray')
        with col2:
            fig

    # 3. Suavização (imagem "embaçada" para diminuir ruído) - "passa baixas"
    img_blur = cv2.GaussianBlur(img_contr_realçado, (3, 3), 2)

    if mostrar_passos:
            fig = plt.figure(figsize=(15, 7))
            plt.title('3 - Blur')
            plt.imshow(img_contr_realçado, cmap='gray')
            with col2:
                fig

    circles = cv2.HoughCircles(
        img_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=13,
        param1=75,
        param2=limiar_detecta,
        minRadius=3,
        maxRadius=30
    )

    if circles is None:
        return 0

    # Changing the dtype  to int
    circles = np.round(circles[0]).astype(int)

    cimg = img_color.copy()

    vivas = []
    mortas = []

        
    for x, y, r in circles:

        # Máscara somente no interior da esfera
        mask = np.zeros_like(img_gray)
        raio_interno = int(r * 0.6)

        cv2.circle(
            mask,
            (x, y),
            raio_interno,
            255,
            -1
        )

        # Intensidade média do interior
        media = cv2.mean(
            img_gray,
            mask=mask
        )[0]

        if media < limiar_classifica:
            # ESFERA VIVA
            vivas.append((x, y, r, media))
            # cv2.circle(
            #     cimg,
            #     (x, y),
            #     r,
            #     (0, 0, 255),
            #     1
            # )
            cv2.circle(cimg,(x,y),1,(52, 235, 97),3)
        else:
            # ESFERA MORTA
            mortas.append((x, y, r, media))
            # cv2.circle(
            #     cimg,
            #     (x, y),
            #     r,
            #     (255, 0, 0),
            #     1
            # )
            cv2.circle(cimg,(x,y),1,(255,0,0),3)

        # draw the outer circle
        #cv2.circle(cimg,(x,y),r,(0,255,0),1)
        # draw the center of the circle
        # cv2.circle(cimg,(x,y),1,(255,0,0),3)

    print(circles)
    print('Esferas vivas: ', len(vivas))
    print('Esferas mortas: ', len(mortas))
    print('Esferas totais: ', len(mortas) + len(vivas) )

    with col2:
        fig = plt.figure(figsize=(15, 7))
        plt.title("Esferas Totais")
        plt.axis('off')
        plt.imshow(cimg)
        fig

    num_vivas = len(vivas)
    num_mortas = len(mortas)

    num_total_esferas = num_vivas + num_mortas

    print(f"Número total de esferas: {num_total_esferas}")

    return num_vivas, num_total_esferas

# INTERFACE 
st.set_page_config(layout="wide")
st.title("CALCULADORA DE SOBREVIVÊNCIA DE MICROESFERAS")
st.text("Esta é uma ferramenta focada em processar micrografias de espumas metálicas sintáticas para encontrar a taxa de sobrevivência das microesferas de vidro. " \
"Adicione a imagem e, se ela tive rodapé, selecione a opção 'Remover Rodapé'. Teste a análise com o valor padrão de corte (190) para filtrar através da cor quais são as microesferas vivas e as mortas." \
"Ajuste também o limiar de detcção para refinar o resultado. " \
"Na imagem analisada os pontos vermelhos indicam as esferas mortas e os pontos verdes indicam as esferas vivas. É recomendado utilizar imagens de 500 a 200 micrometros de aproximação.")

col1, col2 = st.columns([1,1])
with col1: 
    uploaded_files = st.file_uploader("Upload data", accept_multiple_files=True, type=["png", "jpeg", "jpg", "tif"])

    chk_mostrar_passos = st.toggle('Mostrar Passos')
    remover_rodape = st.toggle('Remover Rodapé')

    # valor de corte da intensidade
    limiar_classifica = st.slider ("Limiar de corte para cor de 0 (preto) a 255 (branco)", 0, 255, 190, 10)

    limiar_detecta = st.slider ("Limiar de Detecção: quanto menor, detecta mais esferas", 20, 40, 29, 1)

    if st.button("Analisar"):
        resultados = {
            "Arquivo":[],
            "Nº de Esferas Vivas": [], 
            "Nº de Esferas Mortas": [], 
            "Nº Total de Esferas": [],
            "Sobrevivência (%)": []
        }

        for img in uploaded_files: 

            # Realiza análises
            num_vivas, num_total_esferas = conta_todas(img, limiar_classifica, limiar_detecta, mostrar_passos=chk_mostrar_passos)
            img.seek(0)

            sobrevivencia = num_vivas/num_total_esferas
            print("Sobrevivência: ", 100*sobrevivencia, "%")

            resultados["Arquivo"].append(img.name)
            resultados["Nº de Esferas Vivas"].append(num_vivas)
            resultados["Nº de Esferas Mortas"].append(num_total_esferas - num_vivas)
            resultados["Nº Total de Esferas"].append(num_total_esferas)
            resultados["Sobrevivência (%)"].append(100*sobrevivencia)

        # Mostra tabela com resultados
        st.table(resultados, border="horizontal")


with st.bottom:
    st.caption("© 2026 - LAMP - ICT UNIFESP SJC - Anna Luiza Mirhan")

