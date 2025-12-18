"""
Aplicación de Comparación de Implementación de Redes Neuronales
Supervisadas vs No Supervisadas
Implementación propia vs Librerías
"""

import os
import sys
from pathlib import Path

# Agregar rutas al path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from supervisada.menu_supervisada import menu_supervisada
from noSupervisada.menu_no_supervisada import menu_no_supervisada


def menu_principal():
    """Menú principal de la aplicación"""
    while True:
        print("\n" + "="*60)
        print("COMPARACIÓN REDES NEURONALES")
        print("="*60)
        print("\n1. Redes Neuronales SUPERVISADAS (Backpropagation)")
        print("2. Redes Neuronales NO SUPERVISADAS")
        print("3. Comparar Resultados")
        print("4. Salir")
        print("\n" + "-"*60)
        
        opcion = input("Selecciona una opción (1-4): ").strip()
        
        if opcion == "1":
            menu_supervisada()
        elif opcion == "2":
            menu_no_supervisada()
        elif opcion == "3":
            comparar_resultados()
        elif opcion == "4":
            print("\n¡Hasta luego!")
            sys.exit(0)
        else:
            print("❌ Opción no válida. Intenta de nuevo.")


def comparar_resultados():
    """Función para comparar resultados entre modelos"""
    print("\n" + "="*60)
    print("COMPARACIÓN DE RESULTADOS")
    print("="*60)
    print("\nFuncionalidad en desarrollo...")
    print("Aquí se mostrarán comparativas entre:")
    print("- Modelos propios vs Librerías")
    print("- Supervisados vs No Supervisados")
    print("- Métricas de rendimiento")
    input("\nPresiona Enter para continuar...")


def main():
    """Función principal"""
    print("\n" + "="*60)
    print("BIENVENIDO A LA APLICACIÓN DE COMPARACIÓN")
    print("DE REDES NEURONALES")
    print("="*60)
    
    # Crear directorios necesarios si no existen
    Path("datos").mkdir(exist_ok=True)
    Path("modelos").mkdir(exist_ok=True)
    Path("resultados").mkdir(exist_ok=True)
    
    print("\n✅ Inicializando aplicación...")
    print("📁 Directorios creados/verificados")
    
    menu_principal()


if __name__ == "__main__":
    main()
