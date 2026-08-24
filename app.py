import json
from google import genai
from google.genai import types
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Generador de Océanos Azules KDP", layout="wide")
st.title("🌊 KDP Blue Ocean Generator")
st.markdown("Generador avanzado de ángulos diferenciadores y micro-nichos.")

if "df_ideas" not in st.session_state:
  st.session_state.df_ideas = None

with st.sidebar:
  st.header("🔑 Credenciales")
  api_key_gemini = st.text_input("API Key de Gemini:", type="password")

  if not api_key_gemini:
    st.warning("⚠️ Ingresa tu clave para habilitar la IA.")
    st.stop()

  # --- DETECCIÓN AUTOMÁTICA DE MODELOS DISPONIBLES ---
  try:
    client = genai.Client(api_key=api_key_gemini)
    modelos_disponibles = [
        m.name
        for m in client.models.list()
        if "generateContent" in m.supported_actions
    ]
    modelos_gemini = [m for m in modelos_disponibles if "gemini" in m.lower()]
    if not modelos_gemini:
      modelos_gemini = ["models/gemini-2.5-pro", "models/gemini-2.5-flash"]
  except Exception:
    modelos_gemini = ["models/gemini-2.5-pro", "models/gemini-2.5-flash"]

  modelo_seleccionado = st.selectbox(
      "Modelo de IA:",
      modelos_gemini,
      index=0,
      help="Lista obtenida directamente de tu cuenta de Google AI.",
  )

  st.divider()
  st.header("⚙️ Configuración Estratégica")

  mercado_objetivo = st.radio(
      "Mercado a explorar:",
      ["🇺🇸 Estados Unidos (Inglés)", "🇪🇸🌎 Hispano (Español)"],
  )

  macro_nicho = st.text_input(
      "Macro-Nicho / Pilar de Salud:", value="Insulin Resistance"
  )

  # --- FILTROS DE AUDIENCIA Y FORMATO ---
  sel_audiencia = st.selectbox(
      "Audiencia objetivo:",
      [
          "Cualquiera (Dejar que la IA decida)",
          "Mujeres 35-55 años",
          "Adultos Mayores / Seniors (60+)",
          "Hombres 40+",
          "Cuidadores / Familiares",
          "Profesionales ocupados / Sedentarios",
          "Principiantes absolutos",
          "✏️ Personalizada (Escribir abajo)...",
      ],
  )

  if sel_audiencia == "✏️ Personalizada (Escribir abajo)...":
    audiencia_objetivo = st.text_input(
        "Especifica tu audiencia:", value="Madres en postparto"
    )
  else:
    audiencia_objetivo = sel_audiencia

  sel_formato = st.selectbox(
      "Formato deseado:",
      [
          "Cualquiera",
          "Workbook / Cuaderno de trabajo interactivo",
          "Guía práctica con plan de 28 o 30 días",
          "Diario guiado / Logbook de seguimiento de síntomas",
          "Guía ilustrada de rutinas y ejercicios en casa",
          "Manual paso a paso (High Content)",
          "✏️ Personalizado (Escribir abajo)...",
      ],
  )

  if sel_formato == "✏️ Personalizado (Escribir abajo)...":
    tipo_formato = st.text_input(
        "Especifica tu formato:", value="Libro de recetas en 15 min"
    )
  else:
    tipo_formato = sel_formato

  cantidad = st.slider(
      "Cantidad de nichos a generar", min_value=3, max_value=15, value=7
  )
  buscar_btn = st.button("🚀 Generar Océanos Azules", type="primary")

# --- GENERACIÓN DE IDEAS ---
if buscar_btn:
  if mercado_objetivo == "🇺🇸 Estados Unidos (Inglés)":
    idioma = "INGLÉS"
    contexto = "Amazon.com (Mercado US)"
  else:
    idioma = "ESPAÑOL"
    contexto = "Mercado de habla hispana (Amazon.es / Amazon.com.mx)"

  with st.spinner(
      f"🧠 Generando estrategias con {modelo_seleccionado} para"
      f" '{macro_nicho}'..."
  ):
    try:
      client = genai.Client(api_key=api_key_gemini)

      prompt = f"""
            Actúa como un estratega de élite en Amazon KDP y marketing orgánico.
            Tu misión es encontrar "Océanos Azules" altamente rentables y sin explotar para el macro-nicho: "{macro_nicho}".
            El mercado objetivo es: {contexto}.
            Audiencia objetivo preferente: {audiencia_objetivo}.
            Formato preferente: {tipo_formato}.
      
            REGLAS ESTRICTAS PARA 'long_tail_keyword':
            1. Longitud: Debe tener entre 3 y 5 palabras (máximo 6). Evita frases de 8 o más palabras.
            2. Una sola condición principal: NO mezcles múltiples enfermedades o síntomas en la misma frase (ej. elige 'perimenopause' o 'hashimoto', no las amontones todas juntas).
            3. Intención de búsqueda real: Debe sonar exactamente como lo escribiría un comprador en la barra de búsqueda de Amazon (ej. combinando problema + público o formato), evitando terminología puramente clínica o poética.

            No me des ideas genéricas. Busca intersecciones de alta demanda y baja competencia cruzando el problema de salud con la audiencia y el formato indicados.
            Genera {cantidad} ideas de micro-nichos.
            
            IMPORTANTE: Devuelve ÚNICAMENTE un array JSON válido. Los valores generados deben estar OBLIGATORIAMENTE en {idioma}.
            Estructura exacta del JSON:
            [
              {{
                "long_tail_keyword": "palabra clave exacta con intención real de búsqueda en Amazon",
                "subtitulo_gancho": "un subtítulo magnético optimizado para SEO en KDP",
                "angulo_psicologico": "por qué el cliente DESEA comprar esto (ej. alivio de culpa, necesidad de control, estatus, miedo al dolor)",
                "perfil_competidor_a_vencer": "qué están haciendo mal los libros actuales de la primera página",
                "formato_ideal": "ej. Workbook interactivo / Guía práctica 28 días / Diario guiado"
              }}
            ]
            """

      response = client.models.generate_content(
          model=modelo_seleccionado,
          contents=prompt,
          config=types.GenerateContentConfig(
              temperature=0.8, response_mime_type="application/json"
          ),
      )

      datos = json.loads(response.text)
      st.session_state.df_ideas = pd.DataFrame(datos)
      st.success(
          f"¡Análisis completado exitosamente para el mercado en {idioma}!"
      )
    except Exception as e:
      st.error(f"Error de ejecución: {e}")

# --- TABLA DE RESULTADOS ---
if st.session_state.df_ideas is not None:
  st.subheader("💡 Micro-Nichos de Alta Rentabilidad")
  st.dataframe(
      st.session_state.df_ideas, hide_index=True, use_container_width=True
  )

  st.info(
      "📌 **Siguiente paso:** Copia la 'long_tail_keyword' y valídala"
      " directamente en Amazon.com con tu extensión Titans Quick View."
  )
