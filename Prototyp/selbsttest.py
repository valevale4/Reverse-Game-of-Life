from demo import App,tk,TEAL
import time
def check_display(a):
    canvas=a.canvases[0]
    cells=canvas.find_all()
    assert len(cells)==a.t.size, (len(cells),a.t.shape)
    assert all(canvas.itemcget(item,'fill')==(TEAL if value else '#ffffff')
               for item,value in zip(cells,a.t.flat))
    for c in a.canvases[1:]:
        assert [c.type(item) for item in c.find_all()]==['text']
    assert all(str(btn['state'])=='disabled' for btn in a.buttons.values())

def check_drag(a):
    from types import SimpleNamespace
    a.empty()
    x,y,side=a.layout(a.canvases[0])
    def at(r,c):
        return SimpleNamespace(x=x+c*side+side//2,y=y+r*side+side//2)
    a.click(at(0,0))
    a.drag(at(0,9))
    a.drag(at(0,2))
    a.end_stroke()
    a.drag(at(5,2))
    assert a.t.sum()==10 and a.t[0].all()
    check_display(a)
    a.click(at(0,2))
    a.drag(at(0,7))
    a.end_stroke()
    assert a.t.sum()==4 and not a.t[0,2:8].any()
    a.click(at(1,1))
    a.drag(at(6,6))
    a.drag(at(-1,6))
    a.drag(at(9,6))
    a.end_stroke()
    assert a.t.sum()==11 and not a.t[7,6] and not a.t[8,6]
    check_display(a)
    a.hslu()

def wait(a):
    end=time.monotonic()+65
    while a.job and time.monotonic()<end:
        a.root.update()
        time.sleep(.02)
    assert not a.job

def check_three(a):
    a.size.set('3')
    a.size.event_generate('<<ComboboxSelected>>')
    a.root.update()
    assert a.t.shape==(3,3) and not a.t.any()
    assert str(a.cnn_button['state'])=='disabled'
    check_display(a)
    a.bound.set('Torus')
    a.bound.event_generate('<<ComboboxSelected>>')
    a.root.update()
    a.t[::2,::2]=1
    a.forward()
    assert a.t.sum()==4 and a.t[::2,::2].all()
    a.sat_button.invoke()
    wait(a)
    assert a.results['SAT'][2]==0 and (a.results['SAT'][1]==a.t).all()
    a.bound.set('Fixed Live')
    a.bound.event_generate('<<ComboboxSelected>>')
    a.root.update()
    check_display(a)
    a.sat_button.invoke()
    wait(a)
    assert a.results['SAT'] is None
    a.load_button.invoke()
    assert a.t.shape==(7,20) and str(a.cnn_button['state'])=='normal'
    a.size.set('10')

if __name__=='__main__':
    root=tk.Tk()
    root.withdraw()
    a=App(root)
    try:
        check_drag(a)
        check_three(a)
        a.cnn_button.invoke()
        wait(a)
        assert a.results['CNN'][2]==0
        a.bound.current(1)
        a.gap.current(1)
        a.margin.current(1)
        for box in (a.gap,a.margin):
            box.event_generate('<<ComboboxSelected>>')
        root.update()
        assert a.t.shape==(7,20) and 'CNN' in a.results
        a.load_button.invoke()
        assert a.t.shape==(9,19) and not a.results
        check_display(a)
        original=a.t.copy()
        a.t[0,0]^=1
        a.load_button.invoke()
        assert (a.t==original).all() and 'geladen' in a.help['text']
        a.square_button.invoke()
        assert a.t.shape==(10,10) and not a.t.any()
        check_display(a)
        a.load_button.invoke()
        check_display(a)
        assert (a.t==original).all()
        a.run(False)
        wait(a)
        assert [r[2] for r in a.results.values()]==[1,1,0]
        a.select('Lokale SAT-Reparatur')
        a.bound.current(0)
        a.size.set('5')
        a.empty()
        a.t[0,0]=1
        a.run(True)
        wait(a)
        assert a.results['SAT'] is None
        a.density.set('0')
        a.random()
        assert a.t.sum()==0
        a.density.set('20')
        a.rng=__import__('numpy').random.default_rng(42)
        a.random()
        assert a.t.sum()==5
        a.run(True)
        wait(a)
        assert a.results['SAT'][2]==0
        a.run(False)
        a.stop()
        assert a.job is None
        print('OK: CNN, Zellkorrektur, lokale Reparatur, SAT, UNSAT und Abbruch.')
    finally:a.close()
