from src.train import train, plot_history
from src.callbacks import build_callbacks
from src.preprocessing import load_preprocessed_datasets


def main():
    datasets = load_preprocessed_datasets()
    train_ds, val_ds, _, class_names = datasets
    _, history = train(datasets=(train_ds, val_ds, class_names),
                       callbacks=build_callbacks(val_ds=val_ds))
    plot_history(history)


if __name__ == '__main__':
    main()
