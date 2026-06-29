import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

# Configuration de la page internet
st.set_page_config(page_title="Classificateur Chiens vs Chats", page_icon="🐶", layout="centered")

st.title("🐱 Classificateur Chiens vs Chats 🐶")
st.write("Chargez une photo pour que notre modèle VGG16 détermine s'il s'agit d'un chat ou d'un chien.")

# 1. Chargement du modèle en cache
@st.cache_resource
def load_my_model():
    try:
        # Charge le nouveau fichier au format .keras
        return tf.keras.models.load_model('cat_dog_vgg16 (1).keras')
    except Exception as e:
        st.error(f"Erreur de chargement du modèle : {e}")
        return None

with st.spinner("Chargement du modèle VGG16 entraîné..."):
    model = load_my_model()

# 2. Définition des classes (L'ordre alphabétique correspond aux dossiers de Kaggle : Cat=0, Dog=1)
NAMES_OF_CLASSES = ["Chat", "Chien"]

# 3. Fonction de Prétraitement de l'image
def preprocess_image(pil_image):
    target_size = (224, 224)
    # Redimensionne l'image pour coller aux exigences de ton modèle Colab
    img_resized = ImageOps.fit(pil_image, target_size, Image.Resampling.LANCZOS)
    
    # Conversion en tableau numpy
    img_array = np.asarray(img_resized)
    
    # TRÈS IMPORTANT : Pendant l'entraînement Colab, tu as appliqué "rescale=1./255".
    # Il faut impérativement faire EXACTEMENT la même chose ici pour que l'IA comprenne l'image !
    img_normalized = img_array.astype(np.float32) / 255.0
    
    # Ajout de la dimension "Batch" (1, 224, 224, 3)
    final_tensor = np.expand_dims(img_normalized, axis=0)
    return final_tensor

# 4. Zone de dépôt de l'image
uploaded_file = st.file_uploader("Choisissez une image de chat ou de chien...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    # Mise en page sur deux colonnes
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📸 Image testée")
        st.image(image, use_container_width=True)
        
    with col2:
        st.subheader("🔮 Résultat de l'IA")
        
        if model is not None:
            with st.spinner('Analyse de l\'image...'):
                # Prétraitement
                processed_data = preprocess_image(image)
                
                # Prédiction
                prediction_raw = model.predict(processed_data)[0][0]
                
                # Ton modèle utilise une fonction d'activation 'sigmoid'. 
                # La valeur de sortie est un float unique situé entre 0.0 et 1.0.
                # Plus elle est proche de 0, plus c'est un chat. Proche de 1, c'est un chien.
                if prediction_raw >= 0.5:
                    predicted_label = "Chien 🐶"
                    # Calcul de la confiance pour le chien
                    confidence = prediction_raw * 100
                else:
                    predicted_label = "Chat 🐱"
                    # Calcul de la confiance pour le chat (inverse du score de chien)
                    confidence = (1.0 - prediction_raw) * 100
                
                # Affichage des scores
                st.success(f"**Prédiction :** {predicted_label}")
                st.metric(label="Indice de confiance", value=f"{confidence:.2f}%")
                
                # Graphique des probabilités
                st.write("---")
                st.write("**Probabilités respectives :**")
                prob_dog = float(prediction_raw)
                prob_cat = 1.0 - prob_dog
                
                chart_data = {
                    "Chat": prob_cat,
                    "Chien": prob_dog
                }
                st.bar_chart(chart_data)
        else:
            st.error("Le modèle n'a pas pu être chargé correctement.")