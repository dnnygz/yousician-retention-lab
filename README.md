# Yousician Ukulele · Retention Lab
Demo académica CRISP-DM, Grupo 02 UPC. Diseño Frutiger Aero.

## Streamlit Community Cloud
1. Descomprime el ZIP. Crea un repositorio GitHub y sube el contenido de esta carpeta (incluyendo `.streamlit/`, `data/`, `aero.css`, `app.py` y `requirements.txt`). No subas el ZIP como único archivo.
2. Abre https://share.streamlit.io/ e inicia sesión con GitHub.
3. Create app → selecciona repositorio y rama → Main file path: `app.py`.
4. En Advanced settings selecciona Python 3.12 o 3.13. Pulsa Deploy.

## Ejecutar localmente
Desde la carpeta que contiene app.py, con Python 3.12 o 3.13:
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

La app entrena ambos modelos únicamente con train al arrancar y guarda los objetos en caché. No requiere joblib, API ni credenciales. Test se reserva para evaluación histórica. Las puntuaciones se usan para ordenar prioridades; no son probabilidades calibradas. El objetivo es inactividad en días 15–30, no abandono definitivo.

Antes de publicar, verifica permisos de difusión de los CSV históricos. No cargues datos personales o confidenciales en una instancia pública. No se ha validado una intervención real.
