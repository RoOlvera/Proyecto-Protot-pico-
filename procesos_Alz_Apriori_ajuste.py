#Importamos las librerías que se utilizaran para realizar los cuatro procesos de manera paralela
import os # verificar la existencia de archivos
import time #medir los tiempos de ejecución
import traceback #captura erroes
import multiprocessing as mp #ejecutar los procesos de manera paralela
import pandas as pd #datos csv

#carga de csv Alzheimer
ALZ_CSV= r"C:\Users\chiol\Documents\ComputoAltoRendimiento\alzheimer\data_alzheimer.csv"

#Proceso 1: olvidosalzheimer
#En este primer proceso, definimos la funcion proceso_olvidos_alz, las columnas  Forgetfulness (olvidos) y Diagnosis (diagnostico), son binarias
#por lo cual creamos la condicion, ya que 1, es que los pacientes presentan olvidos y ya tienen el diagnostico de Alzheimer
#para este proceso, obtendremos el porcentaje de pacientes de nuestro dataset, que presentan olvidos y además son diagnosticados con la enfermedad
def proceso_olvidos_alz(q, df):
    try:
        t0 = time.perf_counter()
        #pacientes con olvidos =1 y diagnostico=alzheimer
        condicion = (df["Forgetfulness"]==1)&(df["Diagnosis"]==1)
        #% de pacientes que cumplen con la condicion 
        pct_olvidos = round(float(condicion.mean() * 100),2)
        
        resumen = {
            "n":len(df), #Total de pacientes
            "pct_olvidos":pct_olvidos #%de pacineyes 
        }
        q.put(("ok", "olvidos_alz", time.perf_counter()-t0, resumen))
    except Exception:
        q.put(("error", "olvidos_alz", 0.0, traceback.format_exc()))

#Proceso 2. modelo predictivo
#Para este proceso, necesitaremos ciertas librerias:

from sklearn.model_selection import train_test_split #Separar los datos en conjuntos de entrenamiento y prueba 
from sklearn.pipeline import make_pipeline # Atuomatiza el proceso y evitar errores
from sklearn.preprocessing import StandardScaler #Limpiar y estandarizar los datos
from sklearn.linear_model import LogisticRegression #Algoritmo 
from sklearn.metrics import accuracy_score, roc_auc_score #accuracy_score: Exactitud de predicciones correctas
#roc_auc_score: metrica avanzada, mide que tan bien puede el modelo distinguir entre dos claees

def proceso_modelo(q,df):
    try:
        t0 = time.perf_counter()
        #Variables predictoras:Edad, IMC, colesterol total, presion arterial sistoica , presion arterial diastolica, examnen miimental
        X = df[["Age","BMI","CholesterolTotal","SystolicBP","DiastolicBP","MMSE"]]
        y = df["Diagnosis"].astype(int)

        #Divison de los datos para el entrtenamieno/prueba
        X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 0.25, random_state=7, stratify=y)

        #Modelo de regresion logistica
        modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        modelo.fit(X_train, y_train)

        #prediciciones y metricas
        proba = modelo.predict_proba(X_test)[:,1]
        pred = (proba >= 0.5).astype(int)
        
        resumen = {
            "train_size": len(X_train),
            "test_size": len(X_test),
            "accuracy" : round(float(accuracy_score(y_test, pred)), 4),#Exactitud del modelo  
            "roc_auc" : round(float(roc_auc_score(y_test, proba)), 4), #capcidad discriminativa
        }
        q.put(("ok", "modelo", time.perf_counter()-t0, resumen))
    except Exception:
        q.put(("error", "modelo", 0.0, traceback.format_exc()))

#Proceso 3: Alzaheimer y corazon
def proceso_corazon(q, df):
    try:
        t0 = time.perf_counter()

        resumen = {
            "n": len(df),
            "prevalencia_cardiovascular": round(float((df["CardiovascularDisease"] == 1).mean() * 100), 2),#porcentaje de pacinetes con enfermedad cardiovascular
            "prom_age": round(float(df["Age"].mean()),2), #Edad promedio 
            "prom_cholesterol": round(float(df["CholesterolTotal"].mean()),2), #colesterol promedio
            "pct_systolicBP>=140" : round(float((df["SystolicBP"] >= 140).mean()*100),2), #% de pacientes hipertensos
        }

        q.put(("ok", "corazon", time.perf_counter()-t0, resumen))
    except Exception:
        q.put(("error", "corazon", 0.0, traceback.format_exc()))



#Proceso 4: Alzheimer_Apriori
from mlxtend.frequent_patterns import apriori, association_rules

def proceso_Apriori(q, df):
    try:
        t0 = time.perf_counter()
        
        #Convertir columnas binarias en boleanas
        for col in df.select_dtypes(include="number").columns:
            if set(df[col].unique()) <= {0,1}:
                df[col] = df[col].astype(bool)

        #Selección de las columnas binarias del dataset
        #FamilyHIstoryAlzheimers,CardiovascularDisease,Diabetes,Depression
        #Historial Familiar ALzheimer,Enfermedad Cardiovascular, Diabetes, Depresion
        #Headlnjury,Hypertension,MemoryComplaints,BehavioralProblems,Confusion
        #Lesión Craneal, Hipertensión, Quejas de memoria, Problemas de comportamiento, Confusión
        #Disorientation,PersonalityChanges,DiddicultyCompletingTasks,Forgetfulness,Diagnosis 
        #Desorientacion, Cambios de personalidad, Dificultad para realizar tareas, olvidos, diagnostico con Alzheimer
        binarias = df[["FamilyHistoryAlzheimers","CardiovascularDisease","Diabetes","Depression",
                      "HeadInjury","Hypertension","MemoryComplaints","BehavioralProblems","Confusion",
                     "Disorientation","PersonalityChanges","DifficultyCompletingTasks","Forgetfulness","Diagnosis"]]

        
        
        #APriori
        #frequent_itemsets = apriori(binarias, min_support=0.05, use_colnames=True)
        #rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)
        frequent_itemsets = apriori(binarias, min_support=0.02, use_colnames=True)
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)


        #Numero de reglas de asociacion
        total_reglas = len(rules)
        #Mejor impresion de las reglas
        rules['antecedents'] = rules['antecedents'].apply(lambda x: ' + '.join(list(x)))
        rules['consequents'] = rules['consequents'].apply(lambda x: ' + '.join(list(x)))

        #Reglas resumen y primeras reglas de asociacion
        resumen= {
            1:f"Total de reglas generadas: {total_reglas}",
            2:rules[["antecedents", "consequents", "support", "confidence", "lift"]]. head(10)
        }

        q.put(("ok", "alzheimer", time.perf_counter()-t0, resumen))
    except Exception:
        q.put(("error", "alzheimer", 0.0, traceback.format_exc()))

#BLoque MAin}
if __name__=="__main__":
    mp.freeze_support() #Multiprocesing

    #verificar que e archivo exista 
    if not os.path.exists(ALZ_CSV):
        print("NO EXISTE:", ALZ_CSV)
        raise SystemExit(1)

    #Leer datset una vez, para todos 4 procesos
    df = pd.read_csv(ALZ_CSV)

    #crear contexto de procesos y colas de resultados
    ctx = mp.get_context("spawn")
    q = ctx.Queue()

    #definir los 4 procesos
    p1 = ctx.Process(target= proceso_olvidos_alz, args=(q, df), name= "proc_olvidos_alz")
    p2 = ctx.Process(target= proceso_modelo, args=(q, df), name= "proc_modelo")
    p3 = ctx.Process(target= proceso_corazon, args=(q, df), name= "proc_corazon")
    p4 = ctx.Process(target= proceso_Apriori, args=(q, df), name= "proc_Apriori")

    print("[MAIN] start() 4 procesos")
    t0_total = time.perf_counter()

    #iniciar los procesos
    p1.start(); p2.start(); p3.start(); p4.start()
    #Espera con timepos para evitar bloqueos
    p1.join(30)
    p2.join(60)
    p3.join(30)
    p4.join(30)
    #resultados desde la Queue
    resultados = {}
    for _ in range (4):
        try:
            estado, nombre, dt, payload = q.get(timeout=10)
            resultados[nombre] = (estado, dt, payload)
        except Exception as e:
            print("[MAIN] No llegó mensaje por Queue", repr(e))

    #muestra resultads en orden fijo 
    print("RESULTADOS")
    for nombre in ["olvidos_alz", "modelo", "corazon","alzheimer"]:
        print(f"\n--- {nombre.upper()}---")
        if nombre not in resultados:
            print("SIN RESULTADO")
            continue
        estado, dt, payload = resultados[nombre]
        if estado =="ok":
            print(f"ok tiempo_proceso = {dt:.2f} s")
            print("resumen: ", payload)
        else:
            print("ERROR dentro del proceso: \n", payload)
        #Tiempo total de ejecucion
    print("\n[MAIN] wall_time total:", round(time.perf_counter()-t0_total,2),"s")
