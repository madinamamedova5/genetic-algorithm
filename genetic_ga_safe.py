from tkinter import *
import matplotlib.pyplot as plt
import threading
import random
import numpy as np
import sympy as sp

# ----------------------------
# Безопасная функция evaluate
# ----------------------------

X = sp.symbols('x')  # переменная для выражений

def evaluate(expr: str, val):
    """
    Безопасная функция вычисления выражения от одной переменной x.
    """
    try:
        parsed_expr = sp.sympify(expr)
        f = sp.lambdify(X, parsed_expr, "numpy")
        result = f(val)
        return float(np.asarray(result).item())
    except sp.SympifyError as e:
        raise ValueError(f"Некорректное выражение: {expr}") from e
    except Exception as e:
        raise RuntimeError(f"Ошибка вычисления выражения '{expr}' при x={val}") from e

# ----------------------------
# Инициализация окна для ввода параметров
# ----------------------------

window = Tk()
window.title("Genetic Optimization of Continuous Functions")
window.iconbitmap("GAE.ico")
window.resizable(False, False)
window.geometry('950x380')

# Функция
lbl1 = Label(window, text="Function: ")
lbl1.grid(column=0, row=0, columnspan = 2)

e1_var=StringVar()
e1 = Entry(window ,textvariable = e1_var, width=140)
e1.insert(END, '-1*x[0]**2-100')
e1.grid(column=2, row=0, columnspan = 6, pady=(20, 10), padx=(10, 10))

# Population Size
v2 = IntVar()
s2 = Scale( window, variable = v2, from_ = 50, to = 200, tickinterval=10, orient = HORIZONTAL, length=900, label = "Population Size :")
s2.grid(column=0, row=1, columnspan = 8, padx=(20, 20), pady=(30, 30))

# Alpha
lbl2 = Label(window, text="Alpha: ")
lbl2.grid(column=0, row=2, columnspan = 1)
e2_var=StringVar()
e2 = Entry(window ,textvariable = e2_var, width=15)
e2.insert(END, '0.5')
e2.grid(column=1, row=2, columnspan = 2)

# Deviance
lbl3 = Label(window, text="Deviance: ")
lbl3.grid(column=3, row=2, columnspan = 1)
e3_var=StringVar()
e3 = Entry(window ,textvariable = e3_var, width=15)
e3.insert(END, '2.5')
e3.grid(column=4, row=2, columnspan = 2)

# Mutation Rate
lbl4 = Label(window, text="Mutation Rate: ")
lbl4.grid(column=6, row=2, columnspan = 1)
e4_var=StringVar()
e4 = Entry(window ,textvariable = e4_var, width=15)
e4.insert(END, '0.0001')
e4.grid(column=7, row=2, columnspan = 1)

# Number of Iterations
v3 = IntVar()
s3 = Scale( window, variable = v3, from_ = 100000, to = 1000000, tickinterval=100000, orient = HORIZONTAL, length=900, label = "Number of Iterations :")
s3.grid(column=0, row=3, columnspan = 8,padx=(20, 20), pady=(10, 10))

def GetData():
    global funksiya, pop_size, al_CO, dev, mut1, n_it
    funksiya = str(e1_var.get())
    pop_size = int(v2.get())
    al_CO = float(e2_var.get())
    dev = float(e3_var.get())
    mut1 = float(e4_var.get())
    n_it = int(v3.get())
    window.destroy()

B = Button(window, text ="R U N", command = GetData, width = 30, height=3)
B.grid(column=0, row=7, columnspan = 8,pady=5)
window.mainloop()

# ----------------------------
# Определение размерности функции
# ----------------------------
dim = 1
for i in range(1, 10):
    if f'[{i}]' in funksiya:
        dim = i+1

# ----------------------------
# Параметры алгоритма
# ----------------------------
n_iter = n_it
pop = pop_size
funct = funksiya
alpha = al_CO
mut = mut1
mut_dev = dev

# ----------------------------
# Генетический алгоритм
# ----------------------------

def LFP(popp):
    return [evaluate(funct, popp[k]) for k in range(pop)]

def selection(popp):
    LFPr = LFP(popp)
    array = np.array(LFPr)
    temp = array.argsort()
    ranks = np.empty_like(temp)
    ranks[temp] = np.arange(len(array))
    ranks += 1
    fit = [r/sum(ranks) for r in ranks]
    sampling_l = list(np.random.choice(range(pop), 2*pop, p=fit))
    res_f = [[None,None] for _ in range(pop)]
    for z in range(pop):
        res_f[z][0] = sampling_l.pop(random.randrange(len(sampling_l)))
        res_f[z][1] = sampling_l.pop(random.randrange(len(sampling_l)))
    res_ff = [ [popp[res_f[i][j]] for j in range(2)] for i in range(pop)]
    return res_ff

def crossover(parents):
    b1 = [np.array(par[0]) - alpha*(np.array(par[1])-np.array(par[0])) for par in parents]
    b2 = [np.array(par[1]) + alpha*(np.array(par[1])-np.array(par[0])) for par in parents]
    return [np.random.uniform(b1[i], b2[i]) for i in range(pop)]

def mutation(kids):
    for t in range(pop):
        if random.random() > mut:
            kids[t] = np.array(kids[t]) + random.gauss(0, mut_dev)
    return kids

def maxpo(l1):
    return l1.index(max(l1))

def minpo(l2):
    return l2.index(min(l2))

def elitism(p_o, p_n):
    LFP_o = LFP(p_o)
    LFP_n = LFP(p_n)
    p_n[minpo(LFP_n)] = p_o[maxpo(LFP_o)]
    return p_n

track_i = []
track_m = []

def GA_loop():
    BBB["state"] = "disabled"
    popu= [ [random.randrange(1, 500, 1) for _ in range(dim)] for _ in range(pop)]
    global i
    i = 0
    max_old=[None]*dim
    while i<n_iter:
        popu_old = popu
        parents1 = selection(popu)
        kids1 = crossover(parents1)
        popu_new = mutation(kids1)
        popu = elitism(popu_old, popu_new)
        tops = LFP(popu)
        top_pos = maxpo(tops)
        maximizer = popu[top_pos]
        current_top = evaluate(funct, popu[top_pos])
        if maximizer != max_old:
            ZZZ = f"At iteration {i}\nCurrent maximizer: {maximizer}\nCurrent maximum: {current_top}\n\n"
            textbox.insert(END, ZZZ)
            max_old = maximizer
            if i!=0:
                track_i.append(i)
                track_m.append(current_top)
        CC2.config(text=f"i = {i} x* = {np.array(maximizer).round(3)}")
        CC4.config(text=f"f(x) = {round(current_top,3)}")
        i+=1

def GA_fun():
    GA_thread = threading.Thread(target=GA_loop)
    GA_thread.start()

# ----------------------------
# Окно статуса
# ----------------------------
root = Tk()
root.title("Genetic Optimization of Continuous Functions")
root.geometry('800x600')
root.iconbitmap("GAE.ico")
root.resizable(False, False)

scrollbar = Scrollbar(root)
scrollbar.pack(side=RIGHT, fill=Y)
textbox = Text(root, width=100)
textbox.pack()
textbox.config(yscrollcommand=scrollbar.set)
scrollbar.config(command=textbox.yview)

Label(root, text=f"Dim={dim} f(x)={funct}", font=("Arial", 9)).pack()
Label(root, text=f"Pop={pop} N_iter={n_iter} Alpha={alpha} Deviance={mut_dev} MutRate={mut}", font=("Arial", 8)).pack()
CC1 = Label(root, text="The current maximizer ", font=("Arial", 11)); CC1.pack()
CC2 = Label(root, text="__________________", font=("Arial", 11)); CC2.pack()
CC3 = Label(root, text="The current maximum ", font=("Arial", 11)); CC3.pack()
CC4 = Label(root, text="__________________", font=("Arial", 11)); CC4.pack()
BBB = Button(root, text="S T A R T", command=GA_fun); BBB.pack(padx=5)

def PLOTT():
    plt.plot(track_i, track_m)
    plt.title("GA PROGRESS GRAPH")
    plt.xlabel("Iteration")
    plt.ylabel("Maximum")
    plt.show(block=False)

Button(root, text="P L O T   T H E   C U R R E N T   P R O G R E S S", command=PLOTT).pack(padx=5)
root.mainloop()
