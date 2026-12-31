import numpy as np


def min_det_f(nodes, disp, conn):
    # Abaqus C3D10 edge ordering. Straight reference edges give constant J0.
    ref = nodes[conn[:, :4]]
    j0 = np.linalg.det(ref[:, 1:] - ref[:, :1])
    deformed = (nodes + disp)[conn]
    if conn.shape[1] == 4:
        return float((np.linalg.det(deformed[:, 1:] - deformed[:, :1]) / j0).min())
    dl = np.vstack([-np.ones(3), np.eye(3)])
    values = []
    for l in np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4:
        deriv = [(4 * l[i] - 1) * dl[i] for i in range(4)]
        deriv.extend(
            4 * (l[i] * dl[j] + l[j] * dl[i])
            for i, j in [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
        )
        j0 = np.linalg.det(nodes[conn].transpose(0, 2, 1) @ deriv)
        if not np.all(j0 > 0):
            raise ValueError("bad reference Jacobian")
        values.append((np.linalg.det(deformed.transpose(0, 2, 1) @ deriv) / j0).min())
    return float(min(values))
