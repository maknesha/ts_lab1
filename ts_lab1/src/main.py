from .config import OUTPUT_DIR, PLOTS_DIR, TABLES_DIR
from .utils import ensure_dir
from .synthetic_models import run_synthetic_part
from .real_data_analysis import run_real_data_part


def main():
    ensure_dir(OUTPUT_DIR)
    ensure_dir(PLOTS_DIR)
    ensure_dir(TABLES_DIR)
    run_synthetic_part()
    run_real_data_part()


if __name__ == "__main__":
    main()
