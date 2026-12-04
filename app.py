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


st.markdown("""<div class="aero-hero"><div class="aero-kicker">Yousician Ukulele / Retention Lab</div><h1>Que la música no se detenga.</h1><p>Predicción de inactividad temprana · Grupo 02 · UPC<br>Demo académica con datos históricos, sin conexión a Yousician.</p></div>""", unsafe_allow_html=True)
st.info('Modelo de apoyo a la priorización, no diagnóstico: precisión histórica 22–26 %, solo 14 abandonos en prueba. Las puntuaciones no están calibradas y las asociaciones no implican causalidad.')

t1, t2, t3, t4, t5 = st.tabs(['Resumen', 'Lista de riesgo', 'Capacidad de contacto', 'Estudiante', 'Cargar tus datos'])

# ------------------------------------------------------------------ 1
with t1:
    st.subheader('El problema')
    st.write('Al cerrar la primera semana de un estudiante, el equipo de retención debe decidir **a quién acompañar primero**. '
             'El modelo entrega una puntuación de riesgo de que el estudiante **no tenga ninguna actividad entre los días 15 y 30** desde su registro.')
    c = st.columns(3)
    c[0].info('**Días 0 a 7**\n\nVentana de variables: lo que el modelo puede ver (21 variables por estudiante).')
    c[1].warning('**Días 7 a 14**\n\nVentana de intervención: no se usa como variable. Aquí actuaría el equipo.')
    c[2].error('**Días 15 a 30**\n\nVentana del objetivo: `abandono = 1` si no hay actividad.')

    st.subheader('Datos')
    d = st.columns(4)
    d[0].metric('Estudiantes modelados', f'{len(train) + len(test)}')
    d[1].metric('Entrenamiento', f'{len(train)}', f'{int(train.abandono.sum())} abandonos', delta_color='off')
    d[2].metric('Prueba', f'{len(test)}', f'{int(test.abandono.sum())} abandonos', delta_color='off')
    d[3].metric('Tasa de abandono', f'{pd.concat([train, test]).abandono.mean():.1%}')

    st.subheader('Resultados en el conjunto de prueba (calculados en vivo)')
    filas = []
    for n in MODELOS:
        m = metricas(y_test, PROB[n], UMBRAL[n])
        filas.append({'Modelo': n, 'ROC-AUC': roc_auc_score(y_test, PROB[n]), 'PR-AUC': average_precision_score(y_test, PROB[n]),
                      'Umbral': UMBRAL[n], 'Recall': m['recall'], 'Precisión': m['precisión'],
                      'Detectados': f"{m['detectados']} de {int(y_test.sum())}", 'Falsas alarmas': m['falsas alarmas'],
                      'F2': fbeta_score(y_test, (PROB[n] >= UMBRAL[n]).astype(int), beta=2)})
    st.dataframe(pd.DataFrame(filas).set_index('Modelo').style.format(
        {'ROC-AUC': '{:.3f}', 'PR-AUC': '{:.3f}', 'Umbral': '{:.2f}', 'Recall': '{:.3f}', 'Precisión': '{:.3f}', 'F2': '{:.3f}'}),
        use_container_width=True)
    st.caption(f'Referencia: el azar tendría PR-AUC ≈ {y_test.mean():.3f}. Un modelo que diga "nadie abandona" acierta '
               f'{1 - y_test.mean():.1%} (accuracy) pero detecta 0 abandonos. Con solo {int(y_test.sum())} abandonos en prueba, '
               'la diferencia entre modelos no es concluyente (intervalos bootstrap incluyen 0). Se selecciona la regresión logística.')

# ------------------------------------------------------------------ 2
with t2:
    st.subheader('Lista de riesgo de los estudiantes de prueba')
    a, b = st.columns([1, 2])
    modelo = a.radio('Modelo', [LR_NAME, RF_NAME], horizontal=True)
    umbral = b.slider('Umbral de decisión (marcar como "en riesgo" si la puntuación alcanza o supera el umbral)', 0.05, 0.95, UMBRAL[modelo], 0.01)
    m = metricas(y_test, PROB[modelo], umbral)
    k = st.columns(5)
    k[0].metric('Marcados en riesgo', m['marcados'])
    k[1].metric('Abandonos detectados', f"{m['detectados']} de {int(y_test.sum())}")
    k[2].metric('Falsas alarmas', m['falsas alarmas'])
    k[3].metric('Recall', f"{m['recall']:.1%}")
    k[4].metric('Precisión', f"{m['precisión']:.1%}")
    st.caption('Bajar el umbral detecta más abandonos pero marca más estudiantes por error; subirlo hace lo contrario.')

    lista = pd.DataFrame({'user_id': test['user_id'], 'score_riesgo': PROB[modelo]}).sort_values('score_riesgo', ascending=False).reset_index(drop=True)
    lista.insert(0, 'ranking', lista.index + 1)
    lista['en_riesgo'] = np.where(lista['score_riesgo'] >= umbral, 'Sí', 'No')
    lista['abandono_real (solo demo)'] = lista['user_id'].map(test.set_index('user_id')['abandono']).map({1: 'Inactivo', 0: 'Con actividad'})
    st.dataframe(lista.style.format({'score_riesgo': '{:.1%}'}), use_container_width=True, height=380, hide_index=True)
    st.download_button('Descargar lista (CSV)', lista.drop(columns='abandono_real (solo demo)').to_csv(index=False).encode(),
                       'lista_riesgo.csv', 'text/csv')

# ------------------------------------------------------------------ 3
with t3:
    st.subheader('¿Cuántos abandonos alcanzamos según a cuántos contactemos?')
    modelo3 = st.radio('Modelo ', [LR_NAME, RF_NAME], horizontal=True, key='m3')
    pct = st.slider('Porcentaje de estudiantes de mayor riesgo a contactar', 5, 50, 20, 5, format='%d %%')
    n = int(round(pct / 100 * len(test)))
    orden = np.argsort(-PROB[modelo3])
    capt = int(y_test[orden[:n]].sum())
    azar = y_test.sum() * n / len(test)
    c = st.columns(4)
    c[0].metric('Estudiantes a contactar', n)
    c[1].metric('Abandonos alcanzados', f'{capt} de {int(y_test.sum())}')
    c[2].metric('Con contacto al azar', f'{azar:.1f}')
    c[3].metric('Precisión en ese grupo', f'{capt / n:.1%}')

    xs = np.arange(0, len(test) + 1)
    curva = [0] + list(np.cumsum(y_test[orden]))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(xs / len(test) * 100, curva, color=AZUL, lw=2, label='Modelo')
    ax.plot([0, 100], [0, y_test.sum()], ls='--', color=GRIS, label='Azar')
    ax.axvline(n / len(test) * 100, color=NARANJA, lw=1.2); ax.scatter([n / len(test) * 100], [capt], color=NARANJA, zorder=5)
    ax.set_xlabel('% de estudiantes contactados (de mayor a menor riesgo)'); ax.set_ylabel('Abandonos alcanzados')
    ax.legend(frameon=False); plt.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption('Elegir el porcentaje depende del costo de cada intervención. Identificar el riesgo no demuestra que intervenir reduzca el abandono: eso requiere un piloto con grupo de control.')

# ------------------------------------------------------------------ 4
with t4:
    st.subheader('¿Por qué este estudiante sale con este riesgo?')
    ordenados = list(pd.DataFrame({'u': test['user_id'], 'p': PROB[LR_NAME]}).sort_values('p', ascending=False)['u'])
    uid = st.selectbox('Estudiante (ordenados de mayor a menor riesgo)', ordenados)
    fila = test[test['user_id'] == uid]
    p = float(MODELOS[LR_NAME].predict_proba(fila[FEATS])[:, 1][0])
    c = st.columns(3)
    c[0].metric('Puntuación de riesgo', f'{p:.1%}')
    c[1].metric('Clasificación', 'En riesgo' if p >= UMBRAL[LR_NAME] else 'Sin alerta')
    c[2].metric('Resultado real (demo)', 'Inactivo' if int(fila['abandono'].iloc[0]) == 1 else 'Con actividad')
    aporte = contribuciones(fila).iloc[0]
    top = aporte.reindex(aporte.abs().sort_values(ascending=False).index[:8]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(top.index, top.values, color=[NARANJA if v > 0 else AZUL for v in top.values]); ax.axvline(0, color='black', lw=0.8)
    ax.set_title('Variables que más empujan el riesgo de este estudiante\nnaranja = sube el riesgo, azul = lo baja', fontsize=10)
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption('Los aportes se expresan en la escala log-odds. Aporte = coeficiente de la regresión logística × valor estandarizado de la variable. Son asociaciones, no causas.')

# ------------------------------------------------------------------ 5
with t5:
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
            if df.empty or df['user_id'].isna().any() or df['user_id'].duplicated().any():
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
            out = pd.DataFrame({'user_id': df['user_id'], 'score_riesgo': pr}).sort_values('score_riesgo', ascending=False).reset_index(drop=True)
            out.insert(0, 'ranking', out.index + 1)
            out['en_riesgo'] = np.where(out['score_riesgo'] >= UMBRAL[LR_NAME], 'Sí', 'No')
            st.dataframe(out.style.format({'score_riesgo': '{:.1%}'}), use_container_width=True, hide_index=True)
            st.download_button('Descargar resultado', out.to_csv(index=False).encode(), 'riesgo_resultado.csv', 'text/csv')

st.divider()
st.caption('RETENTION LAB · CRISP-DM / Fase 6 · Prototipo académico. No subir datos personales ni confidenciales a una instancia pública.')
