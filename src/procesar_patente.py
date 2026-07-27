import cv2
import easyocr
import os
import re
import warnings
from ultralytics import YOLO

warnings.filterwarnings("ignore", category=UserWarning)

def validar_patente_exacta(texto_completo_imagen, texto_patente):
    t = re.sub(r'[^A-Z0-9]', '', texto_patente.upper())
    texto_total_upper = texto_completo_imagen.upper()

    if "BRASIL" in texto_total_upper and re.match(r'^[A-Z]{2}\d{3}[A-Z]{2}$', t):
        return f"{t} (Brasil - Nuevo Mercosur)"

    if re.match(r'^[A-Z]{3}\d[A-Z]\d{2}$', t):
        return f"{t} (Brasil - Mercosur)"
    elif re.match(r'^[A-Z]{3}\d{4}$', t):
        return f"{t} (Brasil - Antiguo)"
    elif re.match(r'^[A-Z]{2}\d{3}[A-Z]{2}$', t):
        return f"{t} (Argentina - Nuevo Mercosur)"
    elif re.match(r'^[A-Z]{3}\d{3}$', t):
        return f"{t} (Argentina)"
    elif re.match(r'^[A-Z]{4}\d{2}$', t):
        return f"{t} (Chile - Nuevo)"
    elif re.match(r'^[A-Z]{2}\d{4}$', t):
        return f"{t} (Chile - Antiguo)"
    elif re.match(r'^\d{4}[A-Z]{3}$', t):
        return f"{t} (Bolivia)"
    elif re.match(r'^[A-Z]\d[A-Z]\d{3}$', t) or re.match(r'^[A-Z]{3}\d{3}$', t):
        return f"{t} (Perú)"
    return None

def extraer_patente_valida(fragmentos):
    texto_completo_imagen = " ".join(fragmentos)
    for texto in fragmentos:
        t_limpio = re.sub(r'[^A-Z0-9]', '', texto.upper())
        
        resultado = validar_patente_exacta(texto_completo_imagen, t_limpio)
        if resultado:
            return resultado
            
        if len(t_limpio) >= 7:
            for i in range(len(t_limpio) - 6):
                sub_t = t_limpio[i:i+7]
                resultado_sub = validar_patente_exacta(texto_completo_imagen, sub_t)
                if resultado_sub:
                    return resultado_sub
                    
        if len(t_limpio) >= 6:
            for i in range(len(t_limpio) - 5):
                sub_t = t_limpio[i:i+6]
                resultado_sub = validar_patente_exacta(texto_completo_imagen, sub_t)
                if resultado_sub:
                    return resultado_sub

    return None

def main():
    carpeta_data = "data"
    if not os.path.exists(carpeta_data):
        print("La carpeta data no existe.")
        return

    archivos = [f for f in os.listdir(carpeta_data) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    if not archivos:
        print("No hay imagenes en la carpeta data.")
        return

    print("Cargando modelo de detección (YOLO) y OCR...")
    # Usamos un modelo preentrenado estándar o uno especializado en detección de patentes
    model = YOLO("yolov8n.pt") # Puedes cambiarlo por un modelo custom de patentes si entrenas uno
    reader = EasyOCR_reader = easyocr.Reader(['es', 'en', 'pt'], gpu=False, verbose=False)
    
    for archivo in archivos:
        ruta = os.path.join(carpeta_data, archivo)
        img = cv2.imread(ruta)
        if img is None:
            print(f"Archivo: {archivo} | Estado: No válido")
            continue

        # Detección de objetos con YOLO
        resultados_yolo = model(img, verbose=False)
        patente_info = None

        # Si YOLO encuentra objetos, recortamos los bounding boxes. Si no, usa la imagen completa.
        recortes = []
        for r in resultados_yolo:
            boxes = r.boxes
            for box in boxes:
                # Coordenadas del objeto detectado
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                recorte = img[y1:y2, x1:x2]
                if recorte.size > 0:
                    recortes.append(recorte)

        # Si no detectó nada específico o para asegurar, incluimos la imagen original procesada
        recortes.append(img)

        for recorte in recortes:
            gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
            filtrada = cv2.bilateralFilter(gris, 11, 17, 17)
            
            ocr_resultados = reader.readtext(filtrada, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
            fragmentos = [res[1] for res in ocr_resultados]
            
            patente_info = extraer_patente_valida(fragmentos)
            if patente_info:
                break

        if patente_info:
            print(f"Archivo: {archivo} | Detectado con alta confiabilidad: {patente_info}")
        else:
            print(f"Archivo: {archivo} | Detectado: Sin coincidencia válida")

if __name__ == "__main__":
    main()