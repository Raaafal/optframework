"""Entry point for running experiments.

Examples
--------
Single run::

    python run.py --sam sam --optimizer adamw --model resnet --dataset cifar10 --epochs 50

A novel method across every tiny model, four in parallel::

    python run.py --sam mesa --optimizer kl-soap \
                  --models mlp,cnn,resnet,vit --dataset cifar10 --workers 4
"""
from optframework.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
