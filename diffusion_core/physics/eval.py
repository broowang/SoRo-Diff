from .train import P, Trial, base


def main():
    import numpy as np

    T = Trial(base)
    np.savez(
        P / "cal.npz",
        sid=T.d.ids[T.i],
        **{w: T.d.raw[w][T.i] for w in ("inner", "outer")},
    )
    for j, i in enumerate(T.d.train[:5]):
        T.export(f"multi{j}", 5, 306, i=i)
    for group in "ABC":
        T.load(base if group == "A" else P / (group + "5.pt"))
        for j in (326, 331):
            T.export(
                "v" + str(j) + group,
                10,
                j,
                warm="v" + str(j) + "A" if group != "A" else "",
            )
        for j in (306, 307, 308):
            T.export("d" + str(j) + group, -1, j)


if __name__ == "__main__":
    main()
