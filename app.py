from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, fbeta_score

SEED = 42
LR_NAME, RF_NAME = 'Regresión logística', 'Random Forest'
UMBRAL = {LR_NAME: 0.53, RF_NAME: 0.33}   # elegidos con F2 sobre predicciones de train (fase 4)
AZUL, NARANJA, GRIS = '#087fa5', '#d46b26', '#56788b'
BASE = Path(__file__).resolve().parent

st.set_page_config(page_title='Riesgo de abandono · Yousician', page_icon='🎸', layout='wide')
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110, 'figure.facecolor': '#effaff', 'axes.facecolor': '#effaff', 'text.color': '#153d50', 'axes.labelcolor': '#153d50', 'axes.grid': True, 'grid.alpha': .17, 'axes.axisbelow': True})
st.markdown('<style>' + (BASE / 'aero.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)


@st.cache_resource(show_spinner='Entrenando modelos con el conjunto de entrenamiento…')
def cargar():
    train = pd.read_csv(BASE / 'data/dataset_modelado_train.csv', dtype={'user_id': str})
    test = pd.read_csv(BASE / 'data/dataset_modelado_test.csv', dtype={'user_id': str})
    feats = [c for c in train.columns if c not in ('user_id', 'abandono')]
    lr = Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)), ('esc', StandardScaler()),
                   ('modelo', LogisticRegression(C=0.01, class_weight='balanced', max_iter=5000))])
    rf = Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)),
                   ('modelo', RandomForestClassifier(n_estimators=500, max_depth=5, min_samples_leaf=8, max_features='sqrt',
                                                     class_weight='balanced_subsample', random_state=SEED, n_jobs=-1))])
    lr.fit(train[feats], train['abandono'])
    rf.fit(train[feats], train['abandono'])
    return train, test, feats, {LR_NAME: lr, RF_NAME: rf}


train, test, FEATS, MODELOS = cargar()
y_test = test['abandono'].values
PROB = {n: m.predict_proba(test[FEATS])[:, 1] for n, m in MODELOS.items()}


def contribuciones(df):
    """Aporte de cada variable al riesgo en la regresión logística (coeficiente x valor estandarizado)."""
    m = MODELOS[LR_NAME]
    Xs = m.named_steps['esc'].transform(m.named_steps['imp'].transform(df[FEATS]))
    nombres = m[:-1].get_feature_names_out()
    return pd.DataFrame(Xs * m.named_steps['modelo'].coef_[0], columns=nombres, index=df.index)


def metricas(y, p, umbral):
    pred = (p >= umbral).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return {'marcados': tp + fp, 'detectados': tp, 'falsas alarmas': fp,
            'precisión': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1)}


st.markdown("""<div class="aero-hero"><div class="aero-kicker">Yousician Ukulele / Retention Lab</div><h1>Acompaña su próxima canción.</h1><p>Evalúa la primera semana y descubre a quién acompañar primero.</p></div>""", unsafe_allow_html=True)
st.caption('Demo con datos históricos · Inferencia al instante · Actividad de los días 0 a 7')
ETIQUETAS = dict(zip(FEATS, [
    {'pct_played_in_full_inicial': 'Ejercicios completados', 'pct_restarted_inicial': 'Ejercicios reiniciados',
     'pct_quit_inicial': 'Ejercicios interrumpidos', 'pct_failed_inicial': 'Ejercicios fallidos',
     'pct_weekly_challenge_inicial': 'Retos semanales', 'time_playing_inicial': 'Tiempo de práctica',
     'difficulty_level_inicial': 'Nivel de dificultad', 'pct_sesiones_dia0_inicial': 'Sesiones en el primer día',
     'frac_segunda_mitad_inicial': 'Actividad en la segunda mitad de la semana', 'dias_activos_iniciales': 'Días activos',
     'ultimo_dia_activo_inicial': 'Último día activo', 'success_rate_notes_inicial': 'Acierto en notas',
     'success_rate_chords_inicial': 'Acierto en acordes', 'pct_rejected_inicial': 'Notas rechazadas',
     'avg_timing_offset_inicial': 'Desfase medio de ritmo', 'avg_pitch_offset_inicial': 'Desfase medio de tono',
     'avg_abs_timing_offset_inicial': 'Error absoluto de ritmo', 'avg_abs_pitch_offset_inicial': 'Error absoluto de tono',
     'log_n_sesiones_iniciales': 'Sesiones · log(1+x)', 'log_n_sesiones_practica_inicial': 'Práctica libre · log(1+x)',
     'log_n_ejercicios_inicial': 'Ejercicios · log(1+x)'}[feature] for feature in FEATS]))
individual, equipo = st.tabs(['Inferencia personal', 'Lista de prioridad'])
with individual:
    st.subheader('Prueba con un estudiante')
    st.write('Elige un ejemplo precargado, ajusta su actividad y calcula su prioridad de acompañamiento.')
    orden = np.argsort(PROB[LR_NAME])
    ejemplos = [int(orden[-1]), int(orden[len(orden)//2]), int(orden[0])]
    etiquetas = ['Ejemplo 1 · Prioridad alta', 'Ejemplo 2 · Perfil intermedio', 'Ejemplo 3 · Actividad constante']
    ejemplo = st.selectbox('Ejemplo para la demostración', range(3), format_func=lambda i: etiquetas[i])
    fila = test.iloc[[ejemplos[ejemplo]]]
    st.caption('Actividad histórica real del conjunto de prueba. Los nombres precargados son ficticios.')
    with st.form(f'perfil_{ejemplo}'):
        st.markdown('#### Datos personales')
        a, b = st.columns(2)
        nombre = a.text_input('Nombre del estudiante', ['Lucía', 'Mateo', 'Valentina'][ejemplo], key=f'nombre_{ejemplo}')
        uid = b.text_input('Identificador', str(fila['user_id'].iloc[0]), key=f'uid_{ejemplo}')
        st.caption('Estos datos identifican el resultado. El modelo solo utiliza la actividad de la primera semana.')
        st.markdown('#### Actividad de la primera semana')
        a, b, c = st.columns(3)
        a.metric('Días activos', int(fila['dias_activos_iniciales'].iloc[0]))
        b.metric('Sesiones', round(np.expm1(fila['log_n_sesiones_iniciales'].iloc[0])))
        c.metric('Ejercicios', round(np.expm1(fila['log_n_ejercicios_inicial'].iloc[0])))
        valores = {}
        with st.expander('Ajustar los datos precargados'):
            st.caption('Valores en las unidades originales del dataset. Las proporciones y los volúmenes logarítmicos conservan su escala. Los campos vacíos se completan con la mediana de entrenamiento.')
            columnas = st.columns(2)
            for i, feature in enumerate(FEATS):
                etiqueta = ETIQUETAS[feature]
                valor = fila[feature].iloc[0]
                valores[feature] = columnas[i % 2].number_input(etiqueta, value=None if pd.isna(valor) else float(valor), key=f'{ejemplo}_{feature}', format='%.6f', help=feature)
        enviar = st.form_submit_button('Calcular prioridad', type='primary')
    if enviar:
        if not nombre.strip() or not uid.strip():
            st.error('Completa el nombre y el identificador.')
        else:
            datos = pd.DataFrame([valores], columns=FEATS).astype(float)
            score = float(MODELOS[LR_NAME].predict_proba(datos)[0, 1])
            st.session_state['resultado'] = (nombre.strip(), uid.strip(), score)
    if 'resultado' in st.session_state:
        nombre, uid, score = st.session_state['resultado']
        st.divider()
        st.subheader(f'Resultado para {nombre}')
        st.caption(f'Identificador: {uid} · Último cálculo enviado')
        a, b = st.columns(2)
        a.metric('Índice de riesgo', f'{score * 100:.1f} / 100')
        prioritario = score >= UMBRAL[LR_NAME]
        b.metric('Acompañamiento', 'Prioritario' if prioritario else 'Seguimiento habitual')
        st.write('El índice ordena el acompañamiento según la actividad de la primera semana y anticipa inactividad entre los días 15 y 30.')
        st.info('Siguiente paso sugerido: ofrecer una práctica breve y preguntar qué le está costando.' if prioritario else 'Siguiente paso sugerido: animar a continuar con su rutina de práctica.')

with equipo:
    st.subheader('A quién acompañar primero')
    st.write('Los estudiantes de prueba ya están cargados. Ajusta la capacidad de tu equipo para preparar la lista de contacto.')
    lista = pd.DataFrame({'Identificador': test['user_id'], 'Índice de riesgo': PROB[LR_NAME] * 100}).sort_values('Índice de riesgo', ascending=False).reset_index(drop=True)
    lista.insert(0, 'Prioridad', lista.index + 1)
    cantidad = st.slider('Estudiantes que puedes acompañar', 1, len(lista), round(len(lista) * .2))
    a, b = st.columns(2)
    a.metric('Estudiantes disponibles', len(lista))
    b.metric('Contactar primero', cantidad)
    lista['Plan'] = np.where(lista['Prioridad'] <= cantidad, 'Contactar primero', 'Seguimiento habitual')
    st.caption('Datos históricos de prueba · Ordenados de mayor a menor índice.')
    st.dataframe(lista.style.format({'Índice de riesgo': '{:.1f} / 100'}), hide_index=True, use_container_width=True, height=380)
    st.download_button('Descargar lista de prioridad', lista.to_csv(index=False).encode(), 'lista_prioridad.csv', 'text/csv')
    with st.expander('Evaluar un archivo propio'):
        st.subheader('Puntuar tus propios estudiantes')
        st.write('Sube un CSV con la columna `user_id` y estas 21 variables (las mismas definiciones de la fase 3):')
        st.code(', '.join(FEATS), language=None)
        st.download_button('Descargar plantilla (CSV con 5 estudiantes)', test[['user_id'] + FEATS].head(5).to_csv(index=False).encode(), 'plantilla.csv', 'text/csv')
        up = st.file_uploader('CSV', type='csv')
        if up is not None:
            try:
                df = pd.read_csv(up, dtype={'user_id': str})
            except (ValueError, UnicodeError) as exc:
                st.error(f'No se pudo leer el CSV: {exc}')
                st.stop()
            faltan = [c for c in ['user_id'] + FEATS if c not in df.columns]
            if faltan:
                st.error(f'Faltan columnas: {faltan}')
            else:
                if df.empty or df['user_id'].isna().any() or df['user_id'].str.strip().eq('').any() or df['user_id'].duplicated().any():
                    st.error('El CSV debe tener al menos una fila e identificadores únicos y no vacíos.')
                    st.stop()
                try:
                    df[FEATS] = df[FEATS].apply(pd.to_numeric, errors='raise')
                    if np.isinf(df[FEATS].to_numpy(dtype=float)).any():
                        raise ValueError('Hay valores infinitos.')
                except (ValueError, TypeError) as exc:
                    st.error(f'Las variables deben ser numéricas o vacías: {exc}')
                    st.stop()
                pr = MODELOS[LR_NAME].predict_proba(df[FEATS])[:, 1]
                out = pd.DataFrame({'user_id': df['user_id'], 'indice_riesgo': pr * 100}).sort_values('indice_riesgo', ascending=False).reset_index(drop=True)
                out.insert(0, 'ranking', out.index + 1)
                out['en_riesgo'] = np.where(out['indice_riesgo'] >= UMBRAL[LR_NAME] * 100, 'Sí', 'No')
                st.dataframe(out.style.format({'indice_riesgo': '{:.1f} / 100'}), use_container_width=True, hide_index=True)
                st.download_button('Descargar resultado', out.to_csv(index=False).encode(), 'riesgo_resultado.csv', 'text/csv')

st.divider()
st.caption('RETENTION LAB · Grupo 02 · UPC · Demo académica sin conexión a datos en vivo de Yousician.')
