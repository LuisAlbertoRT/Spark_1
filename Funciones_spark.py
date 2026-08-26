"""
===============================================================================
SOLUCIÓN EXAMEN PRÁCTICO PYSPARK: PAGO_2014 & TIPO DE CAMBIO
===============================================================================
"""

from datetime import datetime, timedelta
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, regexp_replace, row_number, to_timestamp, concat_ws,
    sum as _sum, coalesce, lit, countDistinct, round as _round,
    last, to_date, date_sub
)
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType


def main():
    # -------------------------------------------------------------------------
    # 0. INICIALIZAR SPARKSESSION Y CARGAR DATOS
    # -------------------------------------------------------------------------
    spark = SparkSession.builder \
        .appName("Examen_PySpark_Solucion") \
        .getOrCreate()

    # Cargar tabla PAGO_2014 (Ajusta la ruta según corresponda)
    pago_2014 = spark.read \
        .option("header", "true") \
        .option("delimiter", ";") \
        .csv("PAGO_2014.csv")

    # -------------------------------------------------------------------------
    # EJERCICIO 1: LIMPIEZA DE RFC
    # -------------------------------------------------------------------------
    print("\n--- EJERCICIO 1: Limpieza de RFC ---")
    df_pago_clean = pago_2014.withColumn(
        "RFC", 
        regexp_replace(col("RFC"), "[^a-zA-Z0-9]", "")
    )
    df_pago_clean.show(5, truncate=False)

    # -------------------------------------------------------------------------
    # EJERCICIO 2: DECLARACIONES COMPLEMENTARIAS Y ÚLTIMA DECLARACIÓN
    # -------------------------------------------------------------------------
    print("\n--- EJERCICIO 2: Declaraciones Complementarias y ÚLtimas ---")
    
    # Unir fecha y hora para definir orden cronológico exacto
    df_con_fecha = df_pago_clean.withColumn(
        "fecha_completa", 
        to_timestamp(concat_ws(" ", col("FECHA_PRESENTACION"), col("HORA_DE_PRESENTACION")), "dd/MM/yyyy HH:mm:ss.SS")
    )

    ventana_declaraciones = Window.partitionBy("RFC", "EJERCICIO", "PERIODO", "CLAVE_IMPUESTO") \
                                  .orderBy(col("fecha_completa").desc())

    df_ordenado = df_con_fecha.withColumn("rn", row_number().over(ventana_declaraciones))

    # 2.A: Declaraciones complementarias (presentadas después de la normal, rn > 1)
    df_complementarias = df_ordenado.filter(col("rn") > 1).drop("rn", "fecha_completa")

    # 2.B: ÚLtima declaración de pago presentada (rn == 1)
    df_ejercicio_2b = df_ordenado.filter(col("rn") == 1).drop("rn", "fecha_completa")

    print(f"Total Complementarias: {df_complementarias.count()}")
    print(f"Total Vigentes (Últimas): {df_ejercicio_2b.count()}")

    # -------------------------------------------------------------------------
    # EJERCICIO 3: IMPORTE TOTAL BALL8606057R0 (CLAVE_IMPUESTO = 7)
    # -------------------------------------------------------------------------
    print("\n--- EJERCICIO 3: Importe total RFC BALL8606057R0 (Impuesto 7) ---")
    
    # Formatear importes monetarios a tipo numérico (Double)
    df_preparado = df_ejercicio_2b.withColumn(
        "IMPORTE_ACARGO_NUM", 
        regexp_replace(col("IMPORTE_ACARGO"), r"[\$,]", "").cast(DoubleType())
    ).withColumn(
        "IMPORTE_AFAVOR_NUM", 
        regexp_replace(col("IMPORTE_AFAVOR"), r"[\$,]", "").cast(DoubleType())
    )

    res_ej3 = df_preparado.filter(
        (col("RFC") == "BALL8606057R0") & (col("CLAVE_IMPUESTO") == 7)
    ).agg(
        _sum("IMPORTE_ACARGO_NUM").alias("TOTAL_A_CARGO"),
        _sum("IMPORTE_AFAVOR_NUM").alias("TOTAL_A_FAVOR")
    )
    res_ej3.show()

    # -------------------------------------------------------------------------
    # EJERCICIO 4: SALDOS Y ACUMULADOS
    # -------------------------------------------------------------------------
    print("\n--- EJERCICIO 4: Saldos, Acumulados y Reportes ---")
    
    # 4.A: Saldo individual (cargo - favor)
    df_ej4_a = df_preparado.withColumn(
        "SALDO", 
        coalesce(col("IMPORTE_ACARGO_NUM"), lit(0)) - coalesce(col("IMPORTE_AFAVOR_NUM"), lit(0))
    )

    # 4.B: Saldo acumulado por periodo e impuesto
    ventana_acumulado = Window.partitionBy("CLAVE_IMPUESTO", "EJERCICIO") \
                              .orderBy("PERIODO") \
                              .rowsBetween(Window.unboundedPreceding, Window.currentRow)

    df_ej4_b = df_ej4_a.groupBy("EJERCICIO", "CLAVE_IMPUESTO", "PERIODO") \
        .agg(_sum("SALDO").alias("SALDO_MES")) \
        .withColumn("SALDO_ACUMULADO", _sum("SALDO_MES").over(ventana_acumulado))
    
    print("Saldos acumulados por periodo e impuesto:")
    df_ej4_b.show(12, truncate=False)

    # 4.C: Reporte por contribuyente de saldo total por impuesto
    df_ej4_c = df_ej4_a.groupBy("RFC", "CLAVE_IMPUESTO") \
        .agg(_sum("SALDO").alias("SALDO_TOTAL"))

    # 4.D: Contribuyente con mayor saldo a favor (monto más negativo)
    contribuyente_mayor_favor = df_ej4_c.orderBy(col("SALDO_TOTAL").asc()).first()
    print(f"Contribuyente con mayor saldo a favor: {contribuyente_mayor_favor['RFC']}")
    print(f"Monto a favor: {contribuyente_mayor_favor['SALDO_TOTAL']}")

    # -------------------------------------------------------------------------
    # EJERCICIO 5: NIVEL DE CUMPLIMIENTO
    # -------------------------------------------------------------------------
    print("\n--- EJERCICIO 5: Nivel de Cumplimiento por RFC e Impuesto ---")
    df_cumplimiento = df_ejercicio_2b.groupBy("RFC", "CLAVE_IMPUESTO") \
        .agg(countDistinct("PERIODO").alias("PERIODOS_PRESENTADOS")) \
        .withColumn("NIVEL_CUMPLIMIENTO", _round(col("PERIODOS_PRESENTADOS") / 12, 4))
    
    df_cumplimiento.show(10, truncate=False)

    # -------------------------------------------------------------------------
    # EJERCICIO 6: FUNCIÓN ITERATIVA DE FECHAS
    # -------------------------------------------------------------------------
    print("\n--- EJERCICIO 6: Generación Iterativa de Fechas ---")
    df_fechas_generadas = generar_fechas_iterativas("2014-01-01", 1, 364, spark)
    df_fechas_generadas.show(5)

    # -------------------------------------------------------------------------
    # EJERCICIO 7: COMPLETAR TIPO DE CAMBIO DÍAS INHÁBILES (ART. 20 CFF)
    # -------------------------------------------------------------------------
    print("\n--- EJERCICIO 7: Completar Tipo de Cambio BANXICO ---")
    # Cargar tabla TIPO_CAMBIO (Ajusta la ruta según corresponda)
    tipo_cambio = spark.read.option("header", "true").csv("TIPO_CAMBIO.csv")

    df_tc = tipo_cambio.withColumn("FECHA", to_date(col("FECHA"), "dd/MM/yyyy"))
    df_fechas_todas = df_fechas_generadas.withColumn("FECHA", to_date(col("FECHA"), "yyyy-MM-dd"))

    ventana_tc = Window.orderBy("FECHA").rowsBetween(Window.unboundedPreceding, Window.currentRow)

    df_tc_completo = df_fechas_todas.join(df_tc, on="FECHA", how="left") \
        .withColumn("TIPO_CAMBIO_APLICABLE", last(col("TIPO_CAMBIO"), ignorenulls=True).over(ventana_tc))

    df_tc_completo.show(10)

    # -------------------------------------------------------------------------
    # EJERCICIO 8: CONVERSIÓN DE SALDO A DÓLARES (ART. 20 CFF)
    # -------------------------------------------------------------------------
    print("\n--- EJERCICIO 8: Conversión de Saldo a USD ---")
    
    # Calcular fecha de causación/publicación (día anterior)
    df_pagos = df_ej4_a.withColumn("FECHA_DATO", to_date(col("FECHA_PRESENTACION"), "dd/MM/yyyy")) \
                       .withColumn("FECHA_TC_BUSQUEDA", date_sub(col("FECHA_DATO"), 1))

    df_convertido = df_pagos.join(
        df_tc_completo, 
        df_pagos["FECHA_TC_BUSQUEDA"] == df_tc_completo["FECHA"], 
        how="left"
    ).withColumn(
        "SALDO_USD", 
        _round(col("SALDO") / col("TIPO_CAMBIO_APLICABLE"), 2)
    )

    df_convertido.select("RFC", "FECHA_PRESENTACION", "SALDO", "TIPO_CAMBIO_APLICABLE", "SALDO_USD").show(10)


# -----------------------------------------------------------------------------
# FUNCIÓN AUXILIAR EJERCICIO 6
# -----------------------------------------------------------------------------
def generar_fechas_iterativas(fecha_inicio, dias, iteraciones, spark_session):
    """
    Suma 'dias' a 'fecha_inicio' de forma iterativa por un número dado de 'iteraciones'.
    """
    fechas_lista = [fecha_inicio]
    fecha_dt = datetime.strptime(fecha_inicio, "%Y-%m-%d")
    
    for _ in range(iteraciones):
        fecha_dt += timedelta(days=dias)
        fechas_lista.append(fecha_dt.strftime("%Y-%m-%d"))
        
    return spark_session.createDataFrame([(f,) for f in fechas_lista], ["FECHA"])


if __name__ == "__main__":
    main()