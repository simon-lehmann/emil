// Dump every container menu's slot layout from the vanilla server jar, for bot/src/eye.rs.
//
// Each menu is built the way the game builds it (MenuType.create, or InventoryMenu for the
// player's own inventory screen, which has no MenuType), and each slot's screen position is
// read off the Slot object: x, y in GUI pixels from the screen's top-left corner, as vanilla
// draws it. Nothing here names a screen: a new menu type in a new version is dumped the
// same way.
//
// Output (stdout, JSON): {"<menu id>": {"slots": [[x, y, own, icon], ...], "class": "..."}}
//   slot index = the protocol slot index; own = 1 when the slot is in the player's own
//   inventory (the bottom part of every container screen), 0 when it belongs to the menu;
//   icon = the sprite an empty slot shows (the armor silhouettes, ...) or null.
//   "player" is the inventory screen (E). Menus that cannot be built headless are listed
//   under "_failed" with the reason.
//
// Some menus read their player's world while they are built (recipe access, potion
// brewing, registries). There is no world here, so the player is a stand-in: a
// ServerPlayer, ServerLevel and server allocated without running their constructors,
// with only those few fields filled — an empty recipe book, no potion mixes, the
// built-in registries, and every data-pack registry empty. None of it touches slot
// positions.
//
// Run by tools/eye/bake_gui.py (eclipse-temurin JDK container, server jar + its libraries
// on the classpath).
import java.lang.reflect.Field;
import java.lang.reflect.InvocationHandler;
import java.lang.reflect.Proxy;
import java.util.Optional;
import com.mojang.serialization.Lifecycle;
import net.minecraft.core.MappedRegistry;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.ReloadableServerResources;
import net.minecraft.world.item.crafting.RecipeManager;
import java.util.ArrayList;
import java.util.List;
import net.minecraft.SharedConstants;
import net.minecraft.core.RegistryAccess;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.dedicated.DedicatedServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.item.alchemy.PotionBrewing;
import net.minecraft.world.level.Level;
import net.minecraft.world.entity.EntityEquipment;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.InventoryMenu;
import net.minecraft.world.inventory.MenuType;
import net.minecraft.world.inventory.Slot;

public class DumpMenus {
    static final sun.misc.Unsafe U;
    static {
        try {
            Field f = sun.misc.Unsafe.class.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            U = (sun.misc.Unsafe) f.get(null);
        } catch (ReflectiveOperationException e) {
            throw new RuntimeException(e);
        }
    }

    @SuppressWarnings("unchecked")
    static <T> T blank(Class<T> c) throws InstantiationException {
        return (T) U.allocateInstance(c);
    }

    @SuppressWarnings("deprecation")
    static void put(Object o, Class<?> owner, String field, Object v) throws NoSuchFieldException {
        U.putObject(o, U.objectFieldOffset(owner.getDeclaredField(field)), v);
    }

    /** The built-in registries; a data-pack registry (banner patterns, ...) comes back empty. */
    @SuppressWarnings({"unchecked", "rawtypes"})
    static RegistryAccess registries() {
        RegistryAccess builtIn = RegistryAccess.fromRegistryOfRegistries(BuiltInRegistries.REGISTRY);
        InvocationHandler h = (proxy, m, a) -> {
            if (m.getName().equals("lookup") && a != null && a.length == 1 && a[0] instanceof ResourceKey key) {
                Optional<?> found = builtIn.lookup(key);
                return found.isPresent() ? found : Optional.of(new MappedRegistry(key, Lifecycle.stable()).freeze());
            }
            if (m.isDefault()) return InvocationHandler.invokeDefault(proxy, m, a);
            return m.invoke(builtIn, a);
        };
        return (RegistryAccess) Proxy.newProxyInstance(
            DumpMenus.class.getClassLoader(), new Class<?>[] {RegistryAccess.class}, h);
    }

    /** A player standing in a world that has registries and nothing else. */
    static ServerPlayer standIn() throws Exception {
        RegistryAccess registries = registries();
        ReloadableServerResources managers = blank(ReloadableServerResources.class);
        put(managers, ReloadableServerResources.class, "recipes", new RecipeManager(registries));
        Class<?> rr = Class.forName("net.minecraft.server.MinecraftServer$ReloadableResources");
        var ctor = rr.getDeclaredConstructors()[0]; // a record: (resource manager, managers)
        ctor.setAccessible(true);
        Object resources = ctor.newInstance(null, managers);
        DedicatedServer server = blank(DedicatedServer.class);
        put(server, MinecraftServer.class, "potionBrewing", PotionBrewing.EMPTY);
        put(server, MinecraftServer.class, "resources", resources);
        ServerLevel level = blank(ServerLevel.class);
        put(level, ServerLevel.class, "server", server);
        put(level, Level.class, "registryAccess", registries);
        ServerPlayer player = blank(ServerPlayer.class);
        put(player, Entity.class, "level", level);
        return player;
    }

    static String q(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    static String menu(AbstractContainerMenu m, Inventory inv) {
        List<String> slots = new ArrayList<>();
        for (Slot s : m.slots) {
            var icon = s.getNoItemIcon();
            slots.add("[" + s.x + "," + s.y + "," + (s.container == inv ? 1 : 0) + ","
                + (icon == null ? "null" : q(icon.toString())) + "]");
        }
        return "{\"class\":" + q(m.getClass().getSimpleName()) + ",\"slots\":[" + String.join(",", slots) + "]}";
    }

    public static void main(String[] args) {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        Inventory inv;
        try {
            inv = new Inventory(standIn(), new EntityEquipment());
        } catch (Exception e) {
            throw new RuntimeException("stand-in player", e);
        }
        List<String> out = new ArrayList<>();
        List<String> failed = new ArrayList<>();
        try {
            out.add(q("player") + ":" + menu(new InventoryMenu(inv, true, null), inv));
        } catch (Throwable e) {
            failed.add(q("player") + ":" + q(e.toString()));
        }
        for (MenuType<?> t : BuiltInRegistries.MENU) {
            String id = BuiltInRegistries.MENU.getKey(t).toString();
            try {
                out.add(q(id) + ":" + menu(t.create(0, inv), inv));
            } catch (Throwable e) {
                failed.add(q(id) + ":" + q(e.toString()));
            }
        }
        out.add(q("_failed") + ":{" + String.join(",", failed) + "}");
        Bootstrap.realStdoutPrintln("{" + String.join(",\n", out) + "}");
    }
}
