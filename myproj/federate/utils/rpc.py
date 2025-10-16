import xmlrpc.client
import pickle
import inspect
from typing import TypeVar, Type, Optional, Any, Union, Tuple, Callable
from functools import wraps

T = TypeVar('T')

class RPCError(Exception):
    """RPC Error Class"""
    pass

def rpc_method(func: Callable[[Optional[Tuple]], Optional[Tuple]]) -> Callable:
    """
    Decorator to wrap a function for XML-RPC communication.
    
    - Original function should:
        - Accept a single Tuple argument.
        - Return a tuple.
    """
    sig = inspect.signature(func)
    parameters = list(sig.parameters.values())
    filtered = [p for p in parameters if p.name not in ('self', 'cls')]
    takes_args = len(filtered) > 0
    

    @wraps(func)
    def wrapper(*args) -> Optional[xmlrpc.client.Binary]:
        """ Wrapper function to handle RPC calls."""
        if len(filtered) > 1:
            raise TypeError(f"Function {func.__name__} should accept only one argument, got {len(filtered)}")
        
        
        result: Optional[xmlrpc.client.Binary] = None

        if not takes_args or len(args) <= 1:
            result = func(*args)  # No arguments, call directly
        else:
            binary_arg: Optional[xmlrpc.client.Binary] = args[-1]

            # 1. upack Binary to tuple, if binary_arg is None, use None
            arg: Tuple = pickle.loads(binary_arg.data)
            if not isinstance(arg, (tuple, type(None))):
                raise TypeError(f"Expected tuple, got {type(arg)}")
            
            # 2. call original function return a tuple, or None
            result = func(*args[:-1], arg)

        # 3. pack result tuple to Binary
        if not isinstance(result, (tuple, type(None))):
            raise TypeError(f"Return value must be a tuple, got {type(result)}")
        return xmlrpc.client.Binary(pickle.dumps(result)) if result else None
        
    return wrapper

class RPCClient:
    """
    RPC Client Class for XML-RPC communication.

    This class provides a decorator to call remote methods via XML-RPC.

    Args:
        host (str): The host address of the XML-RPC server.
        port (str): The port number of the XML-RPC server.
        
    - Remote methods should
        - accept a single `arg: Tuple`, 
        - and return a `Tuple`.
    """
    
    def __init__(self, host:str, port:str) -> None:
        """Initialize the RPC client with the server proxy."""
        self.proxy = xmlrpc.client.ServerProxy(f"{host}:{port}", allow_none=True)

    def call(self, func: Callable[[Optional[Tuple]], Optional[Tuple]]) -> Callable:
        """ Decorator to call a remote method via XML-RPC."""

        sig = inspect.signature(func)
        parameters = list(sig.parameters.values())
        filtered = [p for p in parameters if p.name not in ('self', 'cls')]
        takes_args = len(filtered) > 0

        @wraps(func)
        def wrapper(*args) -> Optional[Tuple]:
            if len(filtered) > 1:
                raise TypeError(f"Function {func.__name__} should accept only one argument, got {len(filtered)}")

            # 0. get remote method, required name matches the function name
            remote_method: Callable[[xmlrpc.client.Binary], xmlrpc.client.Binary] \
                = getattr(self.proxy, func.__name__)
                
            result_binary: Optional[xmlrpc.client.Binary] = None

            if not takes_args:
                result_binary = remote_method(*args)  # No arguments, call directly
            else:
                arg: Optional[Tuple]= args[-1]

                # 1. pack the argument as Binary
                if not isinstance(arg, (tuple, type(None))):
                    raise TypeError(f"Expected tuple, got {type(arg)}")
                binary_arg = xmlrpc.client.Binary(pickle.dumps(arg)) if arg else None
            
                # 2. call the remote method, and receive a Binary Tuple
                result_binary = remote_method(*args[:-1], binary_arg)

            # 3. unpack the Binary result to a tuple
            result = pickle.loads(result_binary.data) if result_binary else None
            if not isinstance(result, (tuple, type(None))):
                raise TypeError(f"Return value must be a tuple, got {type(result)}")
            
            return result

        return wrapper