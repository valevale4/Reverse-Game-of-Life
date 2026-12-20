import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import multiprocessing as mp
import time
import tkinter as tk
from tkinter import ttk, messagebox
from gol.core import step_batch
from engine import Boundary,step,target_board,worker,np

NAVY='#17334c'
INK='#19334a'
MUTED='#496779'
TEAL='#006f66'
BG='#eff4f6'
RED='#c33f17'
class App:
    def __init__(self,root):
        self.root=root
        root.title('Reverse Game of Life')
        root.geometry(f'{min(1260,root.winfo_screenwidth()-50)}x{min(790,root.winfo_screenheight()-100)}')
        root.minsize(900,560)
        root.configure(bg=BG)
        self.job=None
        self.results={}
        self.buttons={}
        self.rng=np.random.default_rng()
        def row(color=BG,pad=0):
            f=tk.Frame(root,bg=color)
            f.pack(fill='x',ipady=pad)
            return f
        def label(f,s,size=10,bold=False,color=INK,side='left'):
            obj=tk.Label(f,text=s,font=('Segoe UI',size,'bold' if bold else 'normal'),bg=f['bg'],fg=color)
            obj.pack(side=side,padx=8,pady=4)
            return obj
        def button(f,s,cmd,color='white',fg=INK):
            obj=tk.Button(f,text=s,command=cmd,relief='flat',bd=0,bg=color,fg=fg,activebackground='#c2ebe5',font=('Segoe UI',10,'bold'),padx=10,pady=6,cursor='hand2')
            obj.pack(side='left',padx=4,pady=3)
            return obj
        def combo(f,items,cmd):
            obj=ttk.Combobox(f,values=items,state='readonly',width=max(map(len,items))+2,font=('Segoe UI',10))
            obj.current(0)
            obj.pack(side='left',padx=3)
            obj.bind('<<ComboboxSelected>>',lambda e:cmd())
            return obj
        f=row(NAVY,6)
        label(f,'Reverse Game of Life',16,True,'white')
        label(f,'Ein Schritt zurück',11,False,'#b3dedc')
        self.stats=label(f,'',11,True,'white','right')
        controls=row('white',4)
        left=tk.Frame(controls,bg='white')
        left.pack(side='left',fill='y')
        right=tk.Frame(controls,bg='#e0efed',padx=5)
        right.pack(side='right',fill='y',padx=6)
        def line(frame):
            f=tk.Frame(frame,bg=frame['bg'])
            f.pack(anchor='w',fill='x')
            return f
        f=line(left)
        label(f,'Rand',bold=True)
        self.bound=combo(f,['Fixed Live','Torus'],self.reset)
        label(f,'Brettgrösse',bold=True)
        self.size=combo(f,['3','5','10','15','20'],self.empty)
        self.size.set('10')
        label(f,'Zieldichte ≈',bold=True)
        self.density=tk.StringVar(value='30')
        self.entry=ttk.Spinbox(f,from_=0,to=100,increment=1,width=4,textvariable=self.density,font=('Segoe UI',10))
        self.entry.pack(side='left')
        self.entry.bind('<Return>',lambda e:self.random())
        label(f,'%')
        f=line(left)
        self.square_button=button(f,'Neues Quadrat',self.empty,BG)
        button(f,'Zufallsziel',self.random,BG)
        button(f,'1 Life Schritt',self.forward,BG)
        self.cnn_button=button(f,'CNN + Reparaturen',lambda:self.run(False),TEAL,'white')
        self.sat_button=button(f,'SAT global',lambda:self.run(True),NAVY,'white')
        f=line(right)
        label(f,'HSLU',12,True,TEAL)
        self.load_button=button(f,'Schriftzug laden',self.hslu,TEAL,'white')
        self.flash=None
        self.load_button.pack_configure(side='right')
        self.load_button.configure(relief='raised',bd=2,pady=4,padx=8,width=16,
                                   activebackground='#004f49',activeforeground='white')
        self.load_button.bind('<Enter>',lambda e:self.load_button.configure(bg='#005950'))
        self.load_button.bind('<Leave>',lambda e:self.load_button.configure(bg=TEAL))
        self.load_button.bind('<Return>',lambda e:self.load_button.invoke())
        f=line(right)
        label(f,'Zwischenraum')
        self.gap=combo(f,['2','1'],self.pending_hslu)
        label(f,'Randabstand')
        self.margin=combo(f,['1','2','3','4'],self.pending_hslu)
        self.help=label(row(),' ',10,False,MUTED)
        root.update_idletasks()
        root.minsize(max(900,left.winfo_reqwidth()+right.winfo_reqwidth()+24),560)
        body=tk.Frame(root,bg=BG)
        body.pack(fill='both',expand=True,padx=6)
        self.canvases=[]
        for i,title in enumerate(['Zielbrett','Vorgänger','Nach einem Life-Schritt']):
            body.columnconfigure(i,weight=1,uniform='board')
            box=tk.Frame(body,bg='white')
            box.grid(row=0,column=i,sticky='nsew',padx=4)
            tk.Label(box,text=title,bg='white',fg=NAVY,font=('Segoe UI',12,'bold')).pack(pady=6)
            c=tk.Canvas(box,bg='white',highlightthickness=0)
            c.pack(expand=True,fill='both')
            c.bind('<Configure>',lambda e:self.paint())
            self.canvases.append(c)
        body.rowconfigure(0,weight=1)
        self.stroke_value=None
        self.last_cell=None
        self.canvases[0].bind('<ButtonPress-1>',self.click)
        self.canvases[0].bind('<B1-Motion>',self.drag)
        self.canvases[0].bind('<ButtonRelease-1>',self.end_stroke)
        self.canvases[0].configure(cursor='crosshair')
        f=row()
        label(f,'■  Lebendig',color=TEAL,bold=True)
        label(f,'□  Tot',color=MUTED)
        label(f,'▧  Falsche Zielzelle',color=RED,bold=True)
        label(f,'Klicken zum Umschalten, Ziehen zum Zeichnen oder Löschen.',color=MUTED,side='right')
        f=row()
        for name in ['CNN','Zellkorrektur','Lokale SAT-Reparatur','SAT']:
            self.buttons[name]=button(f,name,lambda k=name:self.select(k))
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.hslu(initial=True)

    def boundary(self):
        return Boundary.WRAP if self.bound.current() else Boundary.FIXED_ONES

    def pending_hslu(self):
        self.load_button.configure(text='Schriftzug laden')
        if not self.job:
            self.help.configure(text='Abstände ausgewählt. Mit «Schriftzug laden» übernimmst du sie ins Zielbrett.',fg=TEAL)

    def hslu(self,initial=False):
        self.t=target_board(int(self.gap.get()),int(self.margin.get()))
        self.reset()
        if not initial:
            h,w=self.t.shape
            self.help.configure(text=f'HSLU geladen auf {h} × {w} Zellen. Für den Vorgänger wähle «CNN + Reparaturen» oder «SAT global».',fg=TEAL)
            self.load_button.configure(text='✓ Geladen')
            self.flash=self.root.after(1400,self.restore_load_button)

    def restore_load_button(self):
        self.load_button.configure(text='Schriftzug laden')
        self.flash=None

    def empty(self):
        self.t=np.zeros((int(self.size.get()),)*2,np.uint8)
        self.reset()

    def random(self):
        try:
            percent=float(self.density.get().strip().replace(',','.'))
            if not 0<=percent<=100:raise ValueError
        except ValueError:
            messagebox.showerror('Zieldichte','Bitte einen Wert von 0 bis 100 eingeben.',parent=self.root)
            self.entry.focus_set()
            return
        n=int(self.size.get())
        want=int(n*n*percent/100+.5)
        # Keep a known predecessor even if this density is unattainable.
        boundary=self.boundary()
        best=None
        distance=n*n+1
        for _ in range(16):
            probabilities=self.rng.uniform(.01,.89,(256,1,1))
            seeds=(self.rng.random((256,n,n))<probabilities).astype(np.uint8)
            seeds[0]=1
            targets=step_batch(seeds,boundary)
            errors=np.abs(targets.sum((1,2),dtype=np.int32)-want)
            i=errors.argmin()
            if errors[i]<distance:
                best=targets[i].copy()
                distance=errors[i]
            if not distance:break
        self.t=best
        self.reset()
        if distance:
            actual=f'{100*self.t.mean():.2f}'.replace('.',',')
            self.help.config(text=f'Zieldichte angenähert. Tatsächliche Dichte des Zufallsziels: {actual} %.')

    def forward(self):
        self.t=step(self.t,self.boundary())
        self.reset()

    def cell_at(self,e):
        x,y,a=self.layout(self.canvases[0])
        r,c=(e.y-y)//a,(e.x-x)//a
        if 0<=r<len(self.t) and 0<=c<self.t.shape[1]:
            return r,c
        return None

    def click(self,e):
        self.end_stroke()
        cell=self.cell_at(e)
        if cell is None:
            return
        value=1-int(self.t[cell])
        self.t[cell]=value
        self.reset()
        self.stroke_value=value
        self.last_cell=cell

    def drag(self,e):
        if self.stroke_value is None:
            return
        cell=self.cell_at(e)
        if cell is None or cell==self.last_cell:
            self.last_cell=cell
            return
        # Fill skipped cells between mouse events, but never bridge an excursion outside.
        r,c=cell
        r0,c0=self.last_cell or cell
        steps=max(1,abs(r-r0),abs(c-c0))
        changed=False
        for i in range(1,steps+1):
            pos=(round(r0+(r-r0)*i/steps),round(c0+(c-c0)*i/steps))
            if self.t[pos]!=self.stroke_value:
                self.t[pos]=self.stroke_value
                changed=True
        self.last_cell=cell
        if changed:
            self.update_stats()
            self.paint()

    def end_stroke(self,event=None):
        self.stroke_value=None
        self.last_cell=None

    def reset(self):
        self.end_stroke()
        self.stop()
        if self.flash is not None:
            self.root.after_cancel(self.flash)
            self.restore_load_button()
        self.results={}
        self.active=None
        small_board=self.t.shape==(3,3)
        self.cnn_button.configure(state='disabled' if small_board else 'normal',
                                  bg=BG if small_board else TEAL,disabledforeground=MUTED,
                                  cursor='arrow' if small_board else 'hand2')
        self.update_stats()
        self.hint()
        self.paint()

    def update_stats(self):
        h,w=self.t.shape
        self.stats.config(text=f'{h} × {w}     {self.t.sum()} lebend     {100*self.t.mean():.2f} % Dichte'.replace('.',','))

    def hint(self):
        if self.t.shape==(3,3):
            self.help.config(text='Mit «SAT global» prüfst du, ob das 3×3-Ziel einen Vorgänger hat. Für 3×3 gibt es kein trainiertes CNN.',fg=MUTED)
            return
        self.help.config(text=('Torus verbindet gegenüberliegende Seiten.' if self.bound.current() else 'Fixed Live hält nur die Zellen ausserhalb des Bretts lebendig.'),fg=MUTED)

    def layout(self,c):
        h,w=self.t.shape
        a=max(1,min((c.winfo_width()-18)//w,(c.winfo_height()-10)//h))
        return (c.winfo_width()-a*w)//2,(c.winfo_height()-a*h)//2,a

    def paint(self):
        res=self.results.get(self.active)
        for name,btn in self.buttons.items():
            r=self.results.get(name)
            score='' if name not in self.results else ('   kein Vorgänger' if r is None else f'   {r[2]} Fehler')
            btn.config(text=name+score,state='normal' if name in self.results else 'disabled',bg=NAVY if self.active==name else 'white',fg='white' if self.active==name else INK)
        for i,c in enumerate(self.canvases):
            c.delete('all')
            data=self.t if i==0 else res[i-1] if res else None
            if data is None:
                c.create_text(c.winfo_width()/2,c.winfo_height()/2,text='—',fill='#9db6c4',font=('Segoe UI',22))
                continue
            x,y,a=self.layout(c)
            for r,j in np.ndindex(data.shape):
                err=i==2 and data[r,j]!=self.t[r,j]
                fill=TEAL if data[r,j] else '#ffffff'
                if err:fill=RED if data[r,j] else '#ffddcc'
                c.create_rectangle(x+j*a,y+r*a,x+(j+1)*a,y+(r+1)*a,fill=fill,outline=RED if err else '#aec2ce',width=2 if err else 1)


    def select(self,k):
        self.active=k
        if not self.job:
            self.hint()
            if self.results[k] is None:
                self.help.config(text='SAT hat bewiesen, dass unter diesem Rand kein Vorgänger existiert.',fg=RED)
        self.paint()

    def run(self,glob):
        self.stop()
        self.pipe,tx=mp.Pipe(False)
        self.job=mp.Process(target=worker,args=(tx,self.t,self.boundary(),glob),daemon=True)
        self.job.start()
        tx.close()
        self.started=time.monotonic()
        self.glob=glob
        self.paint()
        self.poll()

    def poll(self):
        elapsed=time.monotonic()-self.started
        if self.pipe.poll():
            try:result=self.pipe.recv()
            except EOFError:result='Rechenprozess wurde unterbrochen.'
            self.finish()
            if isinstance(result,str):
                self.help.config(text='Technischer Fehler: '+result,fg=RED)
                return
            self.results.update(result)
            self.select('SAT' if self.glob else 'CNN')
        elif elapsed>=60:
            self.finish()
            self.help.config(text='Zeitlimit erreicht. Über die Existenz eines Vorgängers ist damit nichts entschieden.',fg=RED)
        else:
            self.help.config(text=('Globale SAT-Suche' if self.glob else 'CNN und Reparaturen')+f' laufen …   {int(elapsed)} von 60 Sekunden',fg=NAVY)
            self.timer=self.root.after(75,self.poll)

    def finish(self):
        self.job.join(.1)
        if self.job.is_alive():self.job.terminate();self.job.join()
        self.pipe.close()
        self.job=None
        self.paint()

    def stop(self):
        if self.job:
            self.root.after_cancel(self.timer)
            self.finish()
            self.help.config(text='Suche abgebrochen. Keine Aussage zur Lösbarkeit.',fg=RED)

    def close(self):
        self.stop()
        self.root.destroy()

if __name__=='__main__':
    mp.freeze_support()
    root=tk.Tk()
    App(root)
    root.mainloop()
