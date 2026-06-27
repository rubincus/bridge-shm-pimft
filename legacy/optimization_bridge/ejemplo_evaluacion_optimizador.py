"""Ejemplo minimo para conectar un optimizador externo."""

from puente_atirantado_dinamico import (
    default_design,
    design_to_vector,
    design_variable_metadata,
    evaluate_design_vector,
)


def main() -> None:
    variables = design_variable_metadata()
    x = design_to_vector(default_design())
    result = evaluate_design_vector(x)

    print(f"Numero de variables: {len(variables)}")
    print("Primeras variables:")
    for variable, value in zip(variables[:8], x[:8]):
        print(f"  {variable.name}: {value:.6g} [{variable.lower}, {variable.upper}] {variable.unit}")

    print("\nObjetivos:")
    for name, value in result["objectives"].items():
        print(f"  {name}: {value:.6g}")

    print("\nRestricciones g(x) <= 0:")
    for name, value in result["constraints"].items():
        print(f"  {name}: {value:.6g}")

    print(f"\nFactible: {result['feasible']}")


if __name__ == "__main__":
    main()
