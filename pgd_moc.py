import torch
import torch.nn as nn
import copy
import numpy as np
from contextlib import contextmanager


def project_linf(x, a, epsilon):
    """
    Project point x onto the L_infty ball centered at a with radius epsilon
    """
    return torch.clamp(x, a - epsilon, a + epsilon)


def project_l2(x,a, epsilon):
    """
    Project each point in x onto the L2 ball centered at a with radius epsilon
    """

    diff = x-a
    norm = diff.flatten(1).norm(p=2, dim=1)
    #norm = torch.linalg.vector_norm(diff)

    scale = torch.clamp(epsilon / (norm + 1e-12), max=1.0)
    scale = scale.view(-1, *([1] * (x.ndim - 1)))

    return a + scale * diff

def project_l1(x,a,epsilon):
    """
    Project each point in x onto the L1 ball centered at a with radius epsilon
    (following Duchi et al. 2008, sort-based Euclidean projection)
    """

    diff = x-a
    v = diff.flatten(1)
    abs_v = v.abs()
    n = v.shape[1]

    mu, _ = torch.sort(abs_v, dim=1, descending=True)
    cumsum= mu.cumsum(dim=1)
    j = torch.arange(1, n+1, device=x.device, dtype=x.dtype)
    cond = mu*j > cumsum-epsilon
    rho = torch.where(cond, j, torch.zeros_like(j)).max(dim=1).values.clamp(min=1)
    theta = (cumsum.gather(1, rho.long().sub(1).unsqueeze(1))  -epsilon)/rho.unsqueeze(1)
    theta = theta.clamp(min=0)
    w = v.sign() * (abs_v-theta).clamp(min=0)

    points_inside = abs_v.sum(dim=1, keepdim=True) <= epsilon
    w = torch.where(points_inside, v, w)
    return a + w.view_as(diff)


def initialize_perturbation(x,t, norm):

    if norm == "L1":
        delta = torch.empty_like(x).exponential_() #iid Laplace entries normalized in L1
        delta = delta * (2 * torch.randint_like(x,0,2)-1)

        delta_norm = delta.flatten(1).norm(p=1, dim=1, keepdim=True)
        delta_norm = delta_norm.view(-1, *([1]* (x.ndim-1) ))
        delta = delta/ (delta_norm+ 1e-12)
        u = torch.rand(x.shape[0], 1, device=x.device, dtype=x.dtype)
        dimension = x[0].numel()
        radius = t * u.pow(1.0/dimension)
        delta = delta * radius.view(-1, *([1]*(x.ndim-1)))
        return delta 

    elif norm == "L2":
        delta = torch.randn_like(x)

        delta_norm = delta.flatten(1).norm(p=2, dim=1, keepdim=True)
        delta_norm = delta_norm.view(-1, *([1] * (x.ndim - 1)))

        delta = delta / (delta_norm + 1e-12)

        u = torch.rand(x.shape[0], 1,device=x.device,dtype=x.dtype)

        dimension = x[0].numel()
        radius = t * u.pow(1.0 / dimension)

        delta = delta * radius.view(-1, *([1] * (x.ndim - 1)))

        #return torch.zeros_like(x)
        return delta

    
    elif norm == "Linf":
        return torch.empty_like(x).uniform_(-t, t)
    
    else:
        raise Exception(f"Sorry, no implementation for the specified norm: {norm}")



def moc_regularizer(t_values, f, xb, dx, dy, step_size_pgd, clipping_f):
       
    """
    Compute a differentiable approximation of sum_t omega_theta(t) for current minibatch
    """

    #notice despite compute_moc uses a mini batch approach, it recovers in the end the full max, 
    #however in moc_regularizer the update occurs not at the end of an epoch (after exhausting the loader) but the update occurs after each mini-batch is inspected.


    omega_values = []
   
    clean_output = f(xb)
    yb= clean_output.detach()

    for t in t_values:   
        all_moc_values = []


        #during PGD, f_theta(x) is fixed.

        _, delta = pgd_m(t, f, xb, yb, dx, dy, step_size_pgd*t, clipping_f)
        
        #treat the approximate maximizer as fixed for the outer derivative.
        delta = delta.detach()

        if clipping_f is not None:
            adv_x = clipping_f(xb + delta)
        else:
            adv_x = xb + delta

        adv_output = f(adv_x)
        moc_per_example = dy(adv_output,clean_output)

        if (moc_per_example.ndim != 1 or moc_per_example.shape[0] != len(xb)):
            raise ValueError(
                "dy_f must return one value per example. "
                f"Got {tuple(moc_per_example.shape)}"
            )

        omega_values.append(moc_per_example.max())

    moc_regularizer_value = torch.stack(omega_values).sum()
    return moc_regularizer_value, omega_values, t_values


def l1_distance(x,y):
    diff = x-y
    return diff.flatten(1).norm(p=1, dim=1)


def l2_distance(x,y):
    diff = x-y
    return diff.flatten(1).norm(p=2, dim=1)



def linf_distance(x,y):
    diff = x - y
    return diff.flatten(1).norm(p=float('inf'), dim=1)

def pgd_m(t,f,x,z,dx, dy,step_size, clipping_f=None,M=7, n_restarts=1):
    """
    x: a batch of datapoints assumed to be in set S. independence assumption of obs in the batch
    
    z: a batch of datapoints, can be either network output on x i.e. f(x), or original label value for x (i,e, y(x)) 
    
    dx: a norm for which a projection is implemented
    dy: needs to return per-example values. 

    M: int, the number of steps for PGD

    clipping: is a function for the projection of x+delta on a constrained feasible set S, needs to be implemented by the user as it is problem specific. e.g. inputs must live in [0,1]^n

    Notice if y is original value for x, and dy = (criterion) loss function, this just reduces to usual PGD-Attack.
    More generally, this can be used in pgd_moc to compute a moc, under the assumption that dy is a proper metric.  

    This function is deliberately not differentiable wrt network parameters.
    """

    l1_q=99.0 #controls how many pixels each L1 step changes
    if dx=="L1":
        pass
    elif dx=="L2":
        # dx_f = np.linalg.norm 
        # proj_f = project_l2 
        pass
    elif dx=="Linf":
        # dx_f = lambda x: np.linalg.norm(x, ord=np.inf)
        # proj_f = project_linf
        pass
    else:
        raise Exception(f"Sorry, no implementation for the specified norm: {dx}")

    assert M>0

    if t == 0:
        B = x.shape[0]
        return (torch.zeros(B, device=x.device, dtype=x.dtype),torch.zeros_like(x),)


    B = x.shape[0]

    #network pars are fixed throughout the optimization
    best_value = torch.full(
    (B,),
    -float("inf"),
    device=x.device,
    dtype=x.dtype
    )

    best_delta = torch.zeros_like(x)

    
    with torch.enable_grad():
        for _ in range(n_restarts):

            #initialize the adv perturbation, based on the norm type 
            delta = initialize_perturbation(x,t,dx)
            delta= delta.detach().requires_grad_(True)
            #zero_center = torch.zeros_like(delta)


            #PGD
            for _ in range(M):

                if clipping_f!= None:
                    adv_x = clipping_f(x+delta)
                else:
                    adv_x = x + delta
                adv_output = f(adv_x)
            
                #adv_x.requires_grad_(True)
                objective = dy(adv_output,z) #should return shape (B,)

                if objective.ndim != 1 or objective.shape[0] != B:
                    raise ValueError(
                        f"dy_f must return shape ({B},), "
                        f"got {tuple(objective.shape)}"
                    )

                #gradient of each example's objective w.r.t. its own delta assuming examples are independent
                grad = torch.autograd.grad(
                    objective.sum(),
                    delta,
                    retain_graph=False,
                    create_graph=False
                )[0]

                
                #gradient step update based on the specific norm, returns updated delta.
                if dx=="L1":
                    g = grad.flatten(1)
                    n = g.shape[1]
                    k = max(1, int(np.ceil((1.0-l1_q/100.0)*n)))
                    idx = g.abs().topk(k, dim=1).indices
                    e = torch.zeros_like(g).scatter_(1, idx, g.gather(1, idx).sign())
                    e = e/(e.abs().sum(dim=1, keepdim=True)+1e-12)
                    delta = delta + step_size*e.view_as(grad)
                    adv_x = project_l1(x+delta, x, t)
                
                elif dx == "L2":
                    grad_norm = grad.flatten(1).norm(p=2, dim=1, keepdim=True)
                    grad_normalized = grad / (
                        grad_norm.view(B, *([1] * (grad.ndim - 1))) + 1e-12
                    )
                    
                    delta = delta + step_size * grad_normalized

                    adv_x = project_l2(x + delta, x, t) 

                elif dx == "Linf":
                    delta = delta + step_size * grad.sign()
                    adv_x = project_linf(x + delta, x, t)
                    # adv_x = adv_x + step_size * grad.sign()
                    # adv_x = project_linf(adv_x, x, t)
                    # delta_new = adv_x - x

                if clipping_f!=None:
                    adv_x =clipping_f(adv_x)

                delta = adv_x-x
                delta = delta.detach().requires_grad_(True) #we do not construct a graph through the PGD
                
            
            with torch.no_grad():
                if clipping_f!= None:
                    adv_x = clipping_f(x + delta)
                
                delta = adv_x - x
                value = dy(f(adv_x), z)


    

            mask = value > best_value
            best_value[mask] = value[mask]
            best_delta[mask] = delta.detach()[mask]

    return best_value.detach(), best_delta.detach()


def compute_moc(t_values, f, loader, dx, dy, step_size_pgd, clipping_f, device):
    #nondifferentiable
    #enforces monotonicity
    #shall cost len(t_values) times the cost of (one step of) adversarial generation via PGD

    #same as doing [compute_moc(t, ...) for all t in t_grid] where 
    # def compute_moc(t, f, train_loader,  dx, dy, learning_rate, clipping_f):
    #     moc_value = 0
    #     for xb, _ in train_loader:
    #         #compute from x_i the function's output 
    #         yb = f(xb)
    #         mx, _ = pgd_m(t,f,xb,yb,dx, dy,learning_rate, clipping_f)
    #         moc_value = max(moc_value, mx.max().item())
        
    #     return moc_value, t

    was_training = f.training 
    f.eval()   

    moc_values = [torch.tensor(0.0, device=device) for _ in t_values]

    for xb, _ in loader:

        xb = xb.to(device)
        with torch.no_grad():
            yb = f(xb)
            yb = yb.to(device)

        for i, t in enumerate(t_values):

            mx, _ = pgd_m(t, f, xb, yb, dx, dy, step_size_pgd*t, clipping_f)
            moc_values[i] = max(moc_values[i], mx.detach().max())

    moc_values = torch.stack(moc_values).cpu().tolist()

    #enforce monotonicity
    for i in range(1, len(moc_values)):
        moc_values[i] = max(moc_values[i], moc_values[i-1])

   

    #notice that with the mini batch approach (of size B) we get same result as computing moc with batch size = len(trainingset)
    # (thanks to max across all batch results), AS LONG AS drop_last=False in the dataloader
    
    f.train(was_training)
    return moc_values, t_values


def per_example(criterion):
    crit = copy.copy(criterion)        
    crit.reduction = "none"
    def f(out, y):
        l = crit(out, y)
        return l.flatten(1).mean(1) if l.ndim > 1 else l
    return f


def mocreg_training(model, train_loader, epsilon_tr_grid, lambda_c, a, optimizer, criterion, dx, dy, step_size_pgd, clipping_f, device):
    #determines the training mode (vanilla, adv training, mocreg)
    model.train()

    train_loss = torch.zeros((), device=device)
    total_samples = 0
    perform_moc_reg = True

    if lambda_c == 0:
        perform_moc_reg = False

    attack_criterion = per_example(criterion)
    for xb, yb in train_loader:

        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        
        #compute m(a)_{model, x, y, criterion} (generate adv examples for the batch)
        _, deltas = pgd_m(a,model,xb,yb,dx, attack_criterion,step_size_pgd*a, clipping_f)

        adv_input = xb + deltas
        outputs = model(adv_input)
        adv_loss = criterion(outputs, yb)

        if perform_moc_reg:
            #MOC regularizer only considers the observations in the current minibatch.
            moc_loss, omega_values, t_grid = moc_regularizer(epsilon_tr_grid, model, xb, dx, dy, step_size_pgd, clipping_f)
            loss = len(epsilon_tr_grid) * adv_loss + lambda_c * moc_loss #with len(epsilon_tr_grid) * adv_loss + lambda_c * moc_loss, moregeneralMocReg, I think, would need adjs
        else:
            loss = adv_loss

     
        
        loss.backward()
        optimizer.step()

        train_loss += loss.detach() * xb.size(0)
        total_samples += xb.size(0)

    model.eval()

    #it returns the possibility to compute the avg loss across the entire dataset, rather than just returning the loss from the mini-batch.
    return train_loss.item(), total_samples
