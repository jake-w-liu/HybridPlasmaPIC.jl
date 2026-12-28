import mpmath as mp
mp.mp.dps=70
for eta in (mp.mpc(10,12),mp.mpc(50,-3),mp.mpc(0.1,0.2),mp.mpc(1e-30,0)):
    x = abs(eta)**2
    tau=mp.exp(-mp.pi*x)
    beta=mp.sqrt(2*mp.pi*tau)/(eta*mp.gamma(-1j*x))
    print(f'{eta=} {tau=} {beta=}')
    assert abs(abs(beta)**2 + tau**2 - 1) < mp.mpf('1e-63')
